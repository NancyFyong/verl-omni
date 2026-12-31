# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Exercise Qwen-Image V0 OCR LoRA launchers without starting a trainer."""

import os
import subprocess
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

_ROOT = Path(__file__).resolve().parents[3]
_RECIPES = _ROOT / "examples/flowgrpo_trainer/qwen_image"


def _launch(tmp_path, device, *overrides, **env):
    python = tmp_path / "python3"
    python.write_text('#!/usr/bin/env bash\nprintf "%s\\0" "$@"\nexit "${TRAINER_STATUS:-0}"\n')
    python.chmod(0o755)
    toolkit = tmp_path / "ascend toolkit"
    if device == "npu":
        for directory in (toolkit, tmp_path / "nnal/atb"):
            directory.mkdir(parents=True)
            (directory / "set_env.sh").write_text('test "$VERL_DATAPROTO_SERIALIZATION_METHOD" = numpy\n')
    script = "run_qwen_image_ocr_lora_npu.sh" if device == "npu" else "run_qwen_image_ocr_lora.sh"
    return subprocess.run(
        ["bash", str(_RECIPES / script), *overrides],
        cwd=_ROOT,
        env={
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "HOME": str(tmp_path),
            "WORKSPACE": str(tmp_path / "ocr workspace"),
            "ASCEND_HOME_PATH": str(toolkit),
            **env,
        },
        capture_output=True,
        text=True,
        timeout=15,
    )


def _compose(result):
    result.check_returncode()
    args = result.stdout.rstrip("\0").split("\0")
    assert args[:2] == ["-m", "verl_omni.trainer.main_diffusion"]
    with initialize_config_dir(config_dir=str(_ROOT / "verl_omni/trainer/config"), version_base=None):
        return compose(config_name="diffusion_trainer", overrides=args[2:])


@pytest.mark.parametrize("device", ["cuda", "npu"])
def test_ocr_lora_v0_defaults(tmp_path, device):
    cfg = _compose(_launch(tmp_path, device))
    npu = device == "npu"
    policy = cfg.actor_rollout_ref
    assert cfg.trainer.device == device and not cfg.trainer.use_v1
    assert cfg.trainer.n_gpus_per_node == (8 if npu else 4)
    assert cfg.trainer.logger == ["console", "tensorboard" if npu else "wandb"]
    suffix = "_npu" if npu else ""
    assert cfg.trainer.default_local_dir == f"checkpoints/flow_grpo{suffix}/qwen_image_ocr_lora{suffix}"
    assert cfg.data.train_files == str(tmp_path / "ocr workspace/data/ocr/qwen_image/train.parquet")
    assert policy.model.path == "Qwen/Qwen-Image" and policy.model.lora_rank == 64
    assert cfg.algorithm.adv_estimator == policy.actor.diffusion_loss.loss_mode == "flow_grpo"
    assert policy.actor.diffusion_loss.clip_ratio == pytest.approx(1e-4 if npu else 1e-5)
    assert policy.actor.ppo_micro_batch_size_per_gpu == (4 if npu else 16)
    assert policy.model.attn_backend == ("_native_npu" if npu else "_flash_3_varlen_hub")
    assert policy.rollout.rollout_attn_backend == ("TORCH_SDPA" if npu else "FLASH_ATTN_3_HUB")
    assert policy.rollout.tensor_model_parallel_size == (2 if npu else 1)
    assert policy.rollout.agent.num_workers == 4
    packing = {} if npu else {"max_num_seqs": 8, "request_batch_max_wait_ms": 10}
    assert policy.rollout.engine_kwargs.vllm_omni == packing
    assert cfg.reward.reward_model.model_path == "Qwen/Qwen3-VL-8B-Instruct"
    assert cfg.reward.num_workers == (2 if npu else 1)


@pytest.mark.parametrize("device", ["cuda", "npu"])
def test_ocr_lora_v0_overrides(tmp_path, device):
    cfg = _compose(
        _launch(
            tmp_path,
            device,
            "trainer.logger=[console]",
            "trainer.total_training_steps=1",
            NUM_GPUS_ACTOR_ROLLOUT_REWARD="8",
            ROLLOUT_TP="4",
            REWARD_TP="2",
        )
    )
    assert cfg.trainer.logger == ["console"]
    assert cfg.trainer.total_training_steps == 1
    assert cfg.trainer.n_gpus_per_node == 8
    assert cfg.actor_rollout_ref.rollout.tensor_model_parallel_size == 4
    assert cfg.actor_rollout_ref.rollout.agent.num_workers == 2
    assert cfg.reward.reward_model.rollout.tensor_model_parallel_size == 2
    assert cfg.reward.num_workers == 4


@pytest.mark.parametrize("env", [{"ROLLOUT_TP": "0"}, {"REWARD_TP": "3"}, {"NUM_GPUS_ACTOR_ROLLOUT_REWARD": "x"}])
def test_ocr_lora_v0_rejects_invalid_topology(tmp_path, env):
    result = _launch(tmp_path, "cuda", **env)
    assert result.returncode != 0 and "positive multiple" in result.stderr
    assert not result.stdout


@pytest.mark.parametrize("device", ["cuda", "npu"])
def test_ocr_lora_v0_propagates_trainer_status(tmp_path, device):
    assert _launch(tmp_path, device, TRAINER_STATUS="17").returncode == 17

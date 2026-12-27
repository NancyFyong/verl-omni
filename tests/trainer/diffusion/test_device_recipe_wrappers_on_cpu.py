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
"""Check the device launchers at the trainer boundary without a vendor runtime."""

import os
import subprocess
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

_ROOT = Path(__file__).resolve().parents[3]


def _launch(tmp_path, script, **extra):
    trainer = tmp_path / "python3"
    trainer.write_text('#!/usr/bin/env bash\nprintf "%s\\0" "$@" > "$CAPTURE"\nexit "${EXIT_STATUS:-0}"\n')
    trainer.chmod(0o755)
    for name in ("ascend toolkit", "nnal/atb", "model/Ref2VA", "model/transformer_ref"):
        directory = tmp_path / name
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "set_env.sh").write_text('test "$VERL_DATAPROTO_SERIALIZATION_METHOD" = numpy\n')
    capture = tmp_path / "args"
    capture.unlink(missing_ok=True)
    overrides = ["trainer.logger=[console]", "trainer.experiment_name=device test"]
    result = subprocess.run(
        ["bash", str(_ROOT / "examples" / script), *overrides],
        cwd=tmp_path,
        env={
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "CAPTURE": str(capture),
            "HOME": str(tmp_path),
            "ASCEND_HOME_PATH": str(tmp_path / "ascend toolkit"),
            "MODEL_PATH": str(tmp_path / "model"),
            "PICKSCORE_MODEL_PATH": str(tmp_path / "pickscore model"),
            "WORKSPACE": str(tmp_path / "work area"),
            "OUTPUT_DIR": str(tmp_path / "output"),
            "DATA_DIR": str(tmp_path / "train data"),
            **extra,
        },
        capture_output=True,
        text=True,
    )
    if not capture.exists():
        assert result.returncode != 0
        return result, []
    args = capture.read_bytes().rstrip(b"\0").decode().split("\0")
    assert args[-2:] == overrides
    keys = [arg.split("=", 1)[0].lstrip("+") for arg in args[2:-2]]
    assert len(keys) == len(set(keys))
    return result, args


@pytest.mark.parametrize(
    ("recipe", "device", "cuda_count", "device_count", "tp"),
    [
        ("diffusionnft_trainer/qwen_image/run_qwen_image_ocr_lora", "npu", 4, 16, 2),
        ("dpo_trainer/qwen_image/run_qwen_image_online_dpo_lora", "npu", 4, 16, 2),
        ("dpo_trainer/sd35/run_sd35_medium_offline_dpo_lora", "npu", 1, 1, None),
        ("flowgrpo_trainer/bagel/run_bagel_ocr_lora", "npu", 4, 8, 1),
        ("flowgrpo_trainer/ltx2/run_ltx2_3_t2av_lora", "npu", 8, 16, 4),
        ("flowgrpo_trainer/minimax_h3/run_minimax_h3_fl2va_lora_v1", "npu", 8, 16, 4),
        ("flowgrpo_trainer/minimax_h3/run_minimax_h3_ref2va_lora_v1", "npu", 8, 16, 4),
        ("flowgrpo_trainer/minimax_h3/run_minimax_h3_t2va_lora", "npu", 8, 16, 4),
        ("flowgrpo_trainer/minimax_h3/run_minimax_h3_t2va_lora", "mlu", 8, 8, 2),
        ("flowgrpo_trainer/minimax_h3/run_minimax_h3_t2va_lora_v1", "npu", 8, 16, 4),
        ("flowgrpo_trainer/minimax_h3/run_minimax_h3_t2va_lora_v1", "mlu", 8, 8, 2),
        ("flowgrpo_trainer/qwen_image/run_qwen_image_ocr", "npu", 4, 16, 2),
        ("flowgrpo_trainer/qwen_image_edit/run_qwen_image_edit_lora_v1", "npu", 8, 16, 4),
        ("grpoguard_trainer/qwen_image/run_qwen_image_ocr_lora", "npu", 4, 8, 2),
        ("mixgrpo_trainer/qwen_image/run_qwen_image_ocr_lora_mixgrpo", "npu", 4, 8, 2),
    ],
)
def test_device_defaults(tmp_path, recipe, device, cuda_count, device_count, tp):
    configs = []
    for suffix, count in [("", cuda_count), (f"_{device}", device_count)]:
        result, args = _launch(tmp_path, f"{recipe}{suffix}.sh")
        assert result.returncode == 0, result.stderr
        module = "main_diffusion_v1" if recipe.endswith("_v1") else "main_diffusion"
        assert args[:2] == ["-m", f"verl_omni.trainer.{module}"]
        with initialize_config_dir(version_base=None, config_dir=str(_ROOT / "verl_omni/trainer/config")):
            cfg = compose(config_name="diffusion_trainer", overrides=args[2:])
        assert cfg.trainer.n_gpus_per_node == count
        assert list(cfg.trainer.logger) == ["console"]
        assert cfg.trainer.use_v1 == recipe.endswith("_v1")
        configs.append(cfg)

    cuda, other = configs
    assert cuda.actor_rollout_ref.model.path == other.actor_rollout_ref.model.path
    assert cuda.data.train_files == other.data.train_files
    assert cuda.actor_rollout_ref.model.algorithm == other.actor_rollout_ref.model.algorithm
    if tp is None:
        assert other.algorithm.trainer_type == "direct_preference"
        assert other.data.custom_cls.name == "OfflineDPODataset"
        assert other.trainer.resume_mode == "auto"
    else:
        rollout = other.actor_rollout_ref.rollout
        assert rollout.tensor_model_parallel_size == tp
        assert rollout.agent.num_workers == device_count // tp
        assert rollout.rollout_attn_backend == "TORCH_SDPA"


def test_veomni_does_not_inherit_fsdp_args(tmp_path):
    recipe = "flowgrpo_trainer/minimax_h3/run_minimax_h3_t2va_lora_v1_npu.sh"
    result, args = _launch(tmp_path, recipe, TRAIN_ENGINE="veomni")
    assert result.returncode == 0, result.stderr
    assert "diffusion/model_engine=veomni_diffusion" in args
    assert not any("fsdp" in arg for arg in args)
    invalid, args = _launch(tmp_path, recipe, ROLLOUT_TP="3")
    assert invalid.returncode != 0 and not args


def test_mmk12_reward_path_and_exit_status(tmp_path):
    recipe = "gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_lora_mmk12_v1_npu.sh"
    result, args = _launch(tmp_path, recipe, REWARD_FUNCTION_PATH="custom reward.py", EXIT_STATUS="17")
    assert result.returncode == 17
    assert args[:2] == ["-m", "verl_omni.trainer.main_omni"]
    assert "reward.custom_reward_function.path=custom reward.py" in args
    assert "trainer.n_gpus_per_node=16" in args

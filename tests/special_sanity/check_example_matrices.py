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

"""Check training README sections against the launchers in a Git snapshot."""

import re
import subprocess
from collections.abc import Iterator

_SECTIONS = (
    "## Quick start",
    "### Prerequisites",
    "### Run",
    "### Verify",
    "## Recipe support matrix",
    "## Feature support matrix",
)
_RECIPE = ("Platform", "Training engine", "Trainer", "Tuning", "Devices", "Status", "Entry point")
_FEATURE = ("Feature", "Scope", "Status", "Evidence or limitation")
_PLATFORMS = {"CUDA", "ROCm", "Ascend NPU", "Cambricon MLU", "Intel XPU"}
_ENGINES = {"FSDP", "FSDP2", "Megatron", "VeOmni", "RL Kernel"}
_STATUSES = {"Available", "Verified", "Experimental", "Unsupported", "Not verified", "N/A"}
_SHARED_FEATURES = ("LoRA weight sync", "CPU offload", "Sequence parallelism", "Tensor parallelism", "Timestep staging")
_LINK = re.compile(r"\[([^\]\n]+)\]\(([^)\s]+)\)")
_BLOB = "https://github.com/verl-project/verl-omni/blob/main/"
_LAUNCH = re.compile(
    r"""^[ \t]*(?:\w+=\S+[ \t]+)*bash[ \t]+["']?(examples/[\w./-]+/run_[\w.-]+\.sh)(?=["'\s]|$)""", re.M
)
_Line = tuple[int, str]


def _sections(source: str) -> tuple[dict[str, list[_Line]], list[_Line]]:
    sections: dict[str, list[_Line]] = {}
    commands = []
    title = ""
    lines = iter(enumerate(source.splitlines(), 1))
    for number, line in lines:
        stripped = line.strip()
        if match := re.match(r"(`{3,}|~{3,})(.*)", stripped):
            fence, language = match[1], match[2].strip()
            block = []
            for _, content in lines:
                marker = content.strip()
                if marker.startswith(fence) and not marker.strip(fence[0]):
                    if language == "bash" and title == "### Run":
                        commands.append((number + 1, "\n".join(block)))
                    break
                block.append(content)
        elif re.match(r"^#{2,3} ", line):
            title = line.rstrip()
            sections.setdefault(title, [(number, title)])
        elif stripped and title:
            sections[title].append((number, stripped))
    return sections, commands


def _table(lines: list[_Line], columns: tuple[str, ...]) -> Iterator[tuple[int, tuple[str, ...]]]:
    rows = [
        (n, tuple(cell.strip() for cell in line[1:-1].split("|")))
        for n, line in lines
        if line.startswith("|") and line.endswith("|")
    ]
    if len(rows) < 3 or rows[-1][0] - rows[0][0] != len(rows) - 1:
        return
    header = rows[0][1]
    if header != columns and not (columns == _RECIPE and header == ("Task", *_RECIPE)):
        return
    if len(rows[1][1]) != len(header) or not all(re.fullmatch(":?-{3,}:?", cell) for cell in rows[1][1]):
        return
    for number, cells in rows[2:]:
        if len(cells) != len(header) or not all(cells):
            yield number, ()
        else:
            yield number, cells[-len(columns) :]


def _row_issues(row: tuple[str, ...]) -> Iterator[str]:
    if not row:
        yield "Fill in every column in the support matrix row."
        return
    status, notes = row[-2:]
    status_link = _LINK.fullmatch(status)
    if status_link:
        status = status_link[1]
    if status not in _STATUSES:
        yield f"Unknown status {status!r}; use one of {', '.join(sorted(_STATUSES))}."
    if status == "Verified":
        links = [url for _, url in _LINK.findall(notes)]
        if status_link:
            links.append(status_link[2])
        if not any(url.startswith("https://") and not url.split("#")[0].endswith(".sh") for url in links):
            yield "Link Verified to the hardware run, not just the launcher."
    if status == "Unsupported" and not status_link:
        reason = _LINK.sub(lambda m: "" if m[2].endswith(".sh") else m[1], notes).strip(" -—")
        if reason in {"", "N/A"}:
            yield "Explain the Unsupported combination or link to its restriction."
    if len(row) == len(_RECIPE):
        if row[0] not in _PLATFORMS:
            yield f"Unknown platform {row[0]!r}; use one of {', '.join(sorted(_PLATFORMS))}."
        if row[1] not in _ENGINES:
            yield f"Unknown training engine {row[1]!r}; use one of {', '.join(sorted(_ENGINES))}."
    else:
        for name in _SHARED_FEATURES:
            if row[0].replace("-", " ").casefold() == name.casefold() and row[0] != name:
                yield f"Use the shared feature name {name!r}."


def _command_issues(commands: list[_Line], recipes: set[str]) -> Iterator[_Line]:
    for start, command in commands:
        try:
            result = subprocess.run(
                ["bash", "--noprofile", "--norc", "-n"],
                input=command,
                text=True,
                capture_output=True,
                env={},
                timeout=5,
            )
        except subprocess.TimeoutExpired:
            yield start, "Quick start Bash syntax check timed out."
            continue
        if result.returncode:
            yield start, f"Fix the Quick start command: {result.stderr.strip()[:200]}"
        launchers = _LAUNCH.findall(command)
        if not launchers:
            yield start, "Run a launcher with bash examples/.../run_*.sh from the repository root."
        for path in launchers:
            if path not in recipes:
                yield start, f"List the Quick start launcher {path} in the recipe support matrix."


def findings(source: str, scripts: set[str], owned: set[str]) -> Iterator[_Line]:
    """Check a page's own recipes, allowing a trainer to link to a model's entry point too."""
    sections, commands = _sections(source)
    if tuple(sections)[: len(_SECTIONS)] != _SECTIONS:
        yield 1, f"Start the README with these sections in order: {', '.join(_SECTIONS)}."
        return
    for title in ("### Prerequisites", "### Verify"):
        if len(sections[title]) == 1:
            yield sections[title][0][0], f"Add instructions under {title}."
    if not commands:
        yield sections["### Run"][0][0], "Include a fenced bash command under ### Run."

    recipes: set[str] = set()
    for title, columns in (("## Recipe support matrix", _RECIPE), ("## Feature support matrix", _FEATURE)):
        rows = list(_table(sections[title], columns))
        if not rows:
            yield sections[title][0][0], f"Add a nonempty table with columns: {' | '.join(columns)}."
        for number, row in rows:
            for issue in _row_issues(row):
                yield number, issue
            if row and columns == _RECIPE:
                paths = {path for path in _script_links(row[-1]) if path.split("/")[-1].startswith("run_")}
                if not paths:
                    yield number, f"Link the entry point to {_BLOB}examples/.../run_*.sh."
                recipes.update(paths)
    yield from _command_issues(commands, recipes)
    listed = recipes.copy()
    for _, line in sections.get("## Benchmarks and tools", ()):
        listed.update(_script_links(line))
    for lines in sections.values():
        for number, line in lines:
            for path in _script_links(line) - scripts:
                yield number, f"Missing launcher in the PR tree: {path}."
    for path in sorted(owned - listed):
        yield sections["## Recipe support matrix"][0][0], f"List {path} in the recipe matrix or Benchmarks and tools."


def _script_links(line: str) -> set[str]:
    return {
        url.removeprefix(_BLOB).split("#")[0]
        for _, url in _LINK.findall(line)
        if url.startswith(_BLOB + "examples/") and url.split("#")[0].endswith(".sh")
    }

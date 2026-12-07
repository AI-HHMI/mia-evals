"""The training stages behind a leaderboard row, and how a table words them.

A scored run is usually initialized from a checkpoint of an earlier run, which had a start of its
own. `derive` follows that chain through mia-train run directories when a row is scored, and the
record keeps it as `provenance.lineage`: the scored run first, then every earlier stage. Copied for
the reason the run's config is: those directories do not last. A producer without such a directory
states its start in the artifact's `pretraining` attribute, and may add a `description`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .record import Submission

#: `init.path` of a run that starts from another run: `<run directory>/checkpoints/step_<N>`.
_CHECKPOINT = re.compile(r"(?P<run_dir>.+)/checkpoints/step_(?P<step>\d+)/?")
#: The launch time mia-train appends to a run directory's name.
_STAMP = re.compile(r"_\d{8}_\d{6}$")
#: The hash a published checkpoint's file name ends in (`..._lvd1689m-8aa4cbdd.pth`).
_HASH = re.compile(r"-[0-9a-f]{8}$")
#: The day in that launch time: when the run started.
_DAY = re.compile(r"_(\d{4})(\d{2})(\d{2})_\d{6}$")

NOT_STATED = "—"


# ------------------------------------------------------------- from a mia-train run directory


def _is_training_config(config: Any) -> bool:
    """Whether `config` is a mia-train resolved config, the only kind `derive` reads."""
    return (isinstance(config, dict) and isinstance(config.get("trainer"), dict)
            and isinstance(config.get("algorithm"), dict))


def _read(path: Path) -> dict[str, Any] | None:
    """A run's resolved config, or None when it is gone, unreadable or not mia-train's."""
    try:
        config = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return config if _is_training_config(config) else None


def _experiment(run_dir: str | None) -> str | None:
    """The experiment a run belongs to, from `<experiment>/runs/<run>`; None in another layout."""
    parts = Path(run_dir).parts if run_dir else ()
    return parts[-3] if len(parts) >= 3 and parts[-2] == "runs" else None


def _run_stage(config: dict[str, Any], run_dir: str | None, step: int | None) -> dict[str, Any]:
    """One training run as the facts a table shows; `step` is the checkpoint the next stage took."""
    run = Path(run_dir).name if run_dir else None
    model, algorithm = config.get("model") or {}, config.get("algorithm") or {}
    trainer = config.get("trainer") or {}
    # `<tag>__<config>`: the tag stands for the experiment, which `experiment` names in full.
    name = str(config.get("experiment_name") or _STAMP.sub("", run or ""))
    stage = {
        "kind": "run",
        "experiment": _experiment(run_dir),
        "config": name.split("__", 1)[-1] or None,
        "run": run,
        "run_dir": run_dir,
        "step": step,
        "algorithm": algorithm.get("name"),
        "decoder": (algorithm.get("kwargs") or {}).get("decoder"),
        "model": model.get("name"),
        "patch_size": (model.get("kwargs") or {}).get("patch_size"),
        "window": (model.get("kwargs") or {}).get("img_size"),
        "steps": trainer.get("max_steps"),
        "seed": trainer.get("seed"),
    }
    return {key: value for key, value in stage.items() if value is not None}


def derive(config: Any, run_dir: str | Path | None) -> list[dict[str, Any]]:
    """The scored run, then every stage before it, nearest first.

    The list ends where the trail does: at a published checkpoint, at `scratch` (no
    initialization), or at a run whose config is gone (`found: false`). It is empty for a config
    that is not mia-train's.
    """
    if not _is_training_config(config):
        return []
    here = None if run_dir is None else str(run_dir)
    stages, seen = [_run_stage(config, here, None)], {here}
    while True:
        init = (config.get("init") or {}).get("path")
        if not init:
            return [*stages, {"kind": "scratch"}]
        match = _CHECKPOINT.fullmatch(str(init))
        if match is None:
            return [*stages, {"kind": "checkpoint", "path": str(init)}]
        parent, step = match["run_dir"], int(match["step"])
        found = None if parent in seen else _read(Path(parent) / "resolved_config.json")
        if found is None:
            return [*stages, {**_run_stage({}, parent, step), "found": False}]
        seen.add(parent)
        config = found
        stages.append(_run_stage(config, parent, step))


# ------------------------------------------------------------------------ what a table says


def stages(submission: Submission) -> list[dict[str, Any]]:
    """The record's stages, the scored run first; none for a producer without a run directory."""
    return [s for s in (submission.provenance.get("lineage") or []) if isinstance(s, dict)]


def _declared(submission: Submission, attribute: str) -> str:
    """An artifact attribute as one line of text; empty when the artifact does not have it."""
    value = (submission.producer.get("artifact_attrs") or {}).get(attribute)
    return "" if value is None else " ".join(str(value).split())


def run_key(submission: Submission) -> str:
    """What makes two entries rows of one run: the producing run's name."""
    return str(submission.producer.get("run") or submission.identifier())


def short_count(value: Any) -> str:
    """A step count as the tables write it: 250000 -> `250k`, 1000000 -> `1M`, 2500 -> `2500`."""
    if value is None:
        return NOT_STATED
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        return str(value)
    if value % 1_000_000 == 0:
        return f"{value // 1_000_000}M"
    return f"{value // 1_000}k" if value % 1_000 == 0 else str(value)


def _parts(stage: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    """A stage in a few words, as `(role, text)` pieces: `lmd_ssl_v3 / 1a_base / step 250k` is an
    experiment, a config and a step, with what joins them under the role `""`."""
    kind = stage.get("kind")
    if kind == "scratch":
        return (("none", "none"),)
    if kind == "checkpoint":
        return (("checkpoint", _HASH.sub("", Path(str(stage.get("path"))).stem)),)
    found = [(role, str(stage[role])) for role in ("experiment", "config") if stage.get(role)]
    if "step" in stage:
        found.append(("step", f"step {short_count(stage['step'])}"))
    parts: list[tuple[str, str]] = []
    for piece in found:
        parts += [("", " / ")] * bool(parts) + [piece]
    return tuple(parts)


def _name(stage: dict[str, Any]) -> str:
    """`_parts` as one string."""
    return "".join(text for _, text in _parts(stage))


def _extent(value: Any) -> str:
    """A patch or window size: `8`, or `16x16x8` when the axes differ."""
    if isinstance(value, list | tuple):
        return str(value[0]) if len(set(value)) == 1 else "x".join(str(v) for v in value)
    return str(value)


def _facts(stage: dict[str, Any], steps: bool = True) -> str:
    """What a run trained: `semantic_seg, unetr decoder · dinov3_vit3d, patch 8, window 256 · 25k
    steps · seed 0`, each part only when the stage records it; `steps` off leaves its length out."""
    trained = [str(stage["algorithm"])] if stage.get("algorithm") else []
    if stage.get("decoder"):
        trained.append(f"{stage['decoder']} decoder")
    network = [str(stage["model"])] if stage.get("model") else []
    network += [f"{word} {_extent(stage[key])}"
                for word, key in (("patch", "patch_size"), ("window", "window")) if key in stage]
    parts = [", ".join(trained), ", ".join(network)]
    if steps and "steps" in stage:
        parts.append(f"{short_count(stage['steps'])} steps")
    if "seed" in stage:
        parts.append(f"seed {stage['seed']}")
    return " · ".join(part for part in parts if part)


def model_label(submission: Submission) -> str:
    """The `model` cell: the run's config name, or the run name of a producer without one."""
    first = next(iter(stages(submission)), {})
    return str(first.get("config") or run_key(submission))


def pretraining_parts(submission: Submission) -> tuple[tuple[str, str], ...]:
    """The `pretraining` cell as `(role, text)` pieces: what the artifact declares, else the stage
    before the scored run. The page gives each role its own color."""
    declared, earlier = _declared(submission, "pretraining"), stages(submission)[1:]
    if declared:
        return (("declared", declared),)
    return _parts(earlier[0]) if earlier else (("none", NOT_STATED),)


def pretraining(submission: Submission) -> str:
    """The `pretraining` cell's text: its pieces joined."""
    return "".join(text for _, text in pretraining_parts(submission))


def _line(label: str, name: list[tuple[str, str]],
          *more: tuple[str, str]) -> tuple[tuple[str, str], ...]:
    """One line of a run's panel in `(role, text)` pieces: its label, the pieces of its name
    joined by ` / `, then each further piece that has any text after a ` · `."""
    pieces = [("label", f"{label}:"), ("", " ")]
    for position, piece in enumerate(name):
        pieces += [("", " / ")] * bool(position) + [piece]
    for piece in more:
        if piece[1]:
            pieces += [("", " · ")] * (len(pieces) > 2) + [piece]
    return tuple(pieces)


def _run_line(label: str, stage: dict[str, Any], scored: bool) -> tuple[tuple[str, str], ...]:
    """A training run's line: its experiment and config name, what it trained, the day it
    started. An earlier run also names the checkpoint the next stage took: `step 25k of 250k`.

    The config name, as the `model` cell has it: the directory's name adds only the experiment's
    tag and the launch time, which the experiment and the day already say.
    """
    name = [(role, str(stage[role])) for role in ("experiment", "config") if stage.get(role)]
    if not scored and "step" in stage:
        whole = f" of {short_count(stage['steps'])}" if "steps" in stage else ""
        name.append(("step", f"step {short_count(stage['step'])}{whole}"))
    day = _DAY.search(str(stage.get("run") or ""))
    gone = stage.get("found") is False
    return _line(label, name, ("facts", _facts(stage, steps=scored)),
                 ("date", f"started {day[1]}-{day[2]}-{day[3]}" if day else ""),
                 ("note", "run directory not found; earlier stages unknown" if gone else ""))


def details(submission: Submission) -> tuple[tuple[tuple[str, str], ...], ...]:
    """A run's panel, each line in `(role, text)` pieces: the artifact's `description`; the scored
    run as `finetuning` (`training` when it started from nothing); every earlier run as
    `pretraining`; and the `base model`, the published checkpoint the first run started from."""
    described = _declared(submission, "description")
    lines = [_line("description", [("declared", described)])] if described else []
    chain = stages(submission)
    started_from_something = len(chain) > 1 and chain[1].get("kind") != "scratch"
    for position, stage in enumerate(chain):
        kind = stage.get("kind")
        if kind == "scratch":
            lines.append(_line("base model", [("none", "none (trained from scratch)")]))
        elif kind == "checkpoint":
            lines.append(_line("base model", [("checkpoint", Path(str(stage.get("path"))).name)]))
        elif position:
            lines.append(_run_line("pretraining", stage, scored=False))
        else:
            label = "finetuning" if started_from_something else "training"
            lines.append(_run_line(label, stage, scored=True))
    return tuple(lines)

"""A row's stages: read from mia-train run directories when it is scored, worded by the tables.

`derive` follows `init.path` from the scored run back to where the trail ends, and each ending is
a different statement: a published checkpoint, no initialization, or a run that is gone. A record
keeps the result, so the tables are tested here from records alone.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import evaluate
from report import lineage
from report.record import Submission


def _run(root: Path, experiment: str, name: str, *, init: str | None, algorithm: str,
         decoder: str | None = None, steps: int = 1000, seed: int = 0) -> Path:
    """A mia-train run directory holding the resolved config `derive` reads."""
    run_dir = root / experiment / "runs" / name
    run_dir.mkdir(parents=True)
    (run_dir / "resolved_config.json").write_text(json.dumps({
        "experiment_name": name.rsplit("_", 2)[0],
        "model": {"name": "dinov3_vit3d", "kwargs": {"patch_size": 8, "img_size": 256}},
        "algorithm": {"name": algorithm, "kwargs": {"decoder": decoder} if decoder else {}},
        "trainer": {"max_steps": steps, "seed": seed},
        "init": None if init is None else {"path": init},
    }))
    return run_dir


def _derive(run_dir: Path) -> list[dict[str, Any]]:
    return lineage.derive(json.loads((run_dir / "resolved_config.json").read_text()), run_dir)


def _lines(record: Submission) -> list[str]:
    """A run's panel as text, a line per stage."""
    return ["".join(text for _, text in line) for line in lineage.details(record)]


def _record(stages: list[dict[str, Any]] | None = None, **attrs: Any) -> Submission:
    return Submission(
        task_name="t", producer={"run": "the_run_20260101_000000", "step": 5000,
                                 "artifact_attrs": attrs},
        scores={}, ranking={}, postprocess={}, region={}, config={},
        provenance={"lineage": stages} if stages else {},
    )


@pytest.mark.unit
def test_the_chain_runs_from_the_scored_run_back_to_a_published_checkpoint(tmp_path):
    published = "/models/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"
    first = _run(tmp_path, "lmd_ssl_v3", "lmd3__1a_base_20261125_011836", init=published,
                 algorithm="simmim", steps=250000)
    scored = _run(tmp_path, "lmd_ssl_v3_cellmap", "lmd3cm__1a_base_250k_20261201_100754",
                  init=f"{first}/checkpoints/step_250000", algorithm="semantic_seg",
                  decoder="unetr", steps=25000)
    assert _derive(scored) == [
        {"kind": "run", "experiment": "lmd_ssl_v3_cellmap", "config": "1a_base_250k",
         "run": "lmd3cm__1a_base_250k_20261201_100754", "run_dir": str(scored),
         "algorithm": "semantic_seg", "decoder": "unetr", "model": "dinov3_vit3d",
         "patch_size": 8, "window": 256, "steps": 25000, "seed": 0},
        {"kind": "run", "experiment": "lmd_ssl_v3", "config": "1a_base",
         "run": "lmd3__1a_base_20261125_011836", "run_dir": str(first), "step": 250000,
         "algorithm": "simmim", "model": "dinov3_vit3d", "patch_size": 8, "window": 256,
         "steps": 250000, "seed": 0},
        {"kind": "checkpoint", "path": published},
    ]

    record = _record(_derive(scored))
    assert lineage.model_label(record) == "1a_base_250k"
    assert lineage.pretraining(record) == "lmd_ssl_v3 / 1a_base / step 250k"
    assert lineage.pretraining_parts(record) == (
        ("experiment", "lmd_ssl_v3"), ("", " / "), ("config", "1a_base"), ("", " / "),
        ("step", "step 250k"))
    # Each stage says what it is; a run says the day it started, an earlier one which of its
    # checkpoints was taken.
    assert _lines(record) == [
        "finetuning: lmd_ssl_v3_cellmap / lmd3cm__1a_base_250k_20261201_100754 · semantic_seg,"
        " unetr decoder · dinov3_vit3d, patch 8, window 256 · 25k steps · seed 0"
        " · started 2026-12-01",
        "pretraining: lmd_ssl_v3 / lmd3__1a_base_20261125_011836 / step 250k of 250k · simmim"
        " · dinov3_vit3d, patch 8, window 256 · seed 0 · started 2026-11-25",
        "base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
    ]
    assert lineage.details(record)[1][:7] == (
        ("label", "pretraining:"), ("", " "), ("experiment", "lmd_ssl_v3"), ("", " / "),
        ("run", "lmd3__1a_base_20261125_011836"), ("", " / "), ("step", "step 250k of 250k"))


@pytest.mark.unit
def test_a_run_without_initialization_ends_the_chain_at_scratch(tmp_path):
    scored = _run(tmp_path, "gary_comparison", "gary__1b_scratch_20260917_093923", init=None,
                  algorithm="affinity_seg", decoder="subpixel")
    stages = _derive(scored)
    assert [stage["kind"] for stage in stages] == ["run", "scratch"]
    record = _record(stages)
    assert lineage.pretraining(record) == "none"
    assert lineage.pretraining_parts(record) == (("none", "none"),)
    assert _lines(record) == [
        "training: gary_comparison / gary__1b_scratch_20260917_093923 · affinity_seg, subpixel"
        " decoder · dinov3_vit3d, patch 8, window 256 · 1k steps · seed 0 · started 2026-09-17",
        "base model: none (trained from scratch)",
    ]

    # Started from a published checkpoint directly: the cell names the file without its hash.
    direct = _run(tmp_path, "gary_comparison", "gary__1a_dinov3_20260916_215544",
                  init="/models/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth",
                  algorithm="affinity_seg")
    assert lineage.pretraining_parts(_record(_derive(direct))) == (
        ("checkpoint", "dinov3_vitl16_pretrain_sat493m"),)


@pytest.mark.unit
def test_a_deleted_ancestor_ends_the_chain_with_its_name_and_step(tmp_path):
    """Two lmd_ssl_v1 pretraining runs were deleted before their fine-tunes were scored: the path
    still names the run and the checkpoint, and nothing says what came before."""
    gone = tmp_path / "lmd_ssl_v1" / "runs" / "lmd1__1a_dinov3_simmim_pretrain_20260825_122541"
    scored = _run(tmp_path, "lmd_ssl_v1", "lmd1__1b_ft_20260827_192022",
                  init=f"{gone}/checkpoints/step_100000/", algorithm="affinity_seg")
    stages = _derive(scored)
    assert stages[1] == {"kind": "run", "experiment": "lmd_ssl_v1",
                         "config": "1a_dinov3_simmim_pretrain", "run": gone.name,
                         "run_dir": str(gone), "step": 100000, "found": False}
    record = _record(stages)
    assert lineage.pretraining(record) == "lmd_ssl_v1 / 1a_dinov3_simmim_pretrain / step 100k"
    assert _lines(record)[0].startswith("finetuning: lmd_ssl_v1 / lmd1__1b_ft_20260827_192022 · ")
    assert _lines(record)[1:] == [
        f"pretraining: lmd_ssl_v1 / {gone.name} / step 100k · started 2026-08-25"
        " · run directory not found; earlier stages unknown"]


@pytest.mark.unit
def test_a_chain_that_returns_to_a_run_it_passed_stops_there(tmp_path):
    name = "exp__loop_20260101_000000"
    run_dir = tmp_path / "exp" / "runs" / name
    scored = _run(tmp_path, "exp", name, init=f"{run_dir}/checkpoints/step_10",
                  algorithm="simmim")
    assert [stage.get("found") for stage in _derive(scored)] == [None, False]


@pytest.mark.unit
def test_only_a_mia_train_config_has_stages():
    assert lineage.derive(None, "/x/runs/y") == []
    assert lineage.derive({"model": "resnet", "epochs": 3}, "/x/runs/y") == []
    # Outside `<experiment>/runs/<run>` the experiment is not known, and is left out.
    stages = lineage.derive({"trainer": {}, "algorithm": {"name": "simmim"},
                             "experiment_name": "plain"}, "/somewhere/plain_20260101_000000")
    assert stages == [{"kind": "run", "config": "plain", "run": "plain_20260101_000000",
                       "run_dir": "/somewhere/plain_20260101_000000", "algorithm": "simmim"},
                      {"kind": "scratch"}]


@pytest.mark.unit
def test_a_producer_without_a_run_directory_declares_its_own_start():
    """The `pretraining` and `description` artifact attributes, shown as written; an attribute
    wins over the recorded stages, and without either the cell says the start is not stated."""
    bare = _record()
    assert lineage.model_label(bare) == "the_run_20260101_000000"
    assert lineage.pretraining(bare) == "—" and lineage.details(bare) == ()
    assert lineage.pretraining_parts(bare) == (("none", "—"),)

    declared = _record(pretraining="Cellpose-SAM (cpsam)", description=" fine-tuned on\n t1 ")
    assert lineage.pretraining_parts(declared) == (("declared", "Cellpose-SAM (cpsam)"),)
    assert _lines(declared) == ["description: fine-tuned on t1"]
    assert lineage.pretraining(_record(pretraining="none")) == "none"

    both = _record([{"kind": "run", "config": "a"}, {"kind": "scratch"}], pretraining="stated")
    assert lineage.pretraining(both) == "stated" and lineage.model_label(both) == "a"
    # A run outside `<experiment>/runs/` has no experiment to name: config and step alone.
    plain = _record([{"kind": "run", "config": "a"}, {"kind": "run", "config": "b", "step": 5000}])
    assert lineage.pretraining_parts(plain) == (("config", "b"), ("", " / "), ("step", "step 5k"))


@pytest.mark.unit
@pytest.mark.parametrize(("value", "text"), [
    (250000, "250k"), (1000000, "1M"), (1500000, "1500k"), (2500, "2500"), (0, "0"), (None, "—"),
])
def test_step_counts_are_written_short(value, text):
    assert lineage.short_count(value) == text


@pytest.mark.unit
def test_scoring_copies_the_stages_into_the_record(tmp_path):
    """`mia-evals score` reads the stages while the run directories exist; a producer's own
    `resolved_config.json` in another shape leaves the record without any."""
    first = _run(tmp_path, "pre", "pre__a_20260101_000000", init=None, algorithm="simmim")
    scored = _run(tmp_path, "ft", "ft__a_10k_20260102_000000",
                  init=f"{first}/checkpoints/step_10000", algorithm="affinity_seg")
    artifact = SimpleNamespace(attrs={})
    provenance = evaluate._provenance(argparse.Namespace(run_dir=scored), artifact)
    assert [stage["kind"] for stage in provenance["lineage"]] == ["run", "run", "scratch"]
    assert provenance["lineage"][1]["step"] == 10000
    assert list(provenance)[-1] == "lineage"

    other = tmp_path / "other"
    other.mkdir()
    (other / "resolved_config.json").write_text(json.dumps({"epochs": 3}))
    assert "lineage" not in evaluate._provenance(argparse.Namespace(run_dir=other), artifact)

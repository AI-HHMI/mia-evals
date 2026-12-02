"""Fileglancer links on the leaderboard: the path mapping and the existence-checked cell."""
from __future__ import annotations

from pathlib import Path

import pytest

from report.links import (
    FALLBACK_RULES,
    FILEGLANCER,
    NEUROGLANCER,
    artifact_directory,
    checkpoint_directory,
    fetch_shares,
    fileglancer_url,
    link_cell,
    load_share_keys,
    neuroglancer_state,
    ome_transform,
    share_url,
    view_entries,
)

SHARES = {
    "/nrs/scicompsoft": "nrs_scicompsoft",
    "/groups/scicompsoft/home": "groups_scicompsoft_home",
    "/groups/scicompsoft/scicompsoft": "groups_scicompsoft_scicompsoft",
    "/groups/miaai/miaai": "groups_miaai_miaai",
}


@pytest.mark.unit
def test_paths_map_to_the_share_with_the_longest_matching_mount():
    assert fileglancer_url("/nrs/scicompsoft/orhane/x/y.zarr", SHARES) == \
        f"{FILEGLANCER}/browse/nrs_scicompsoft/orhane/x/y.zarr"
    assert fileglancer_url("/groups/scicompsoft/home/orhane", SHARES) == \
        f"{FILEGLANCER}/browse/groups_scicompsoft_home/orhane"
    assert fileglancer_url("/nrs/scicompsoft", SHARES) == f"{FILEGLANCER}/browse/nrs_scicompsoft"
    # A prefix match on characters alone is not a mount match: /nrs/scicompsoft2 is not under
    # /nrs/scicompsoft, so it falls through to the naming rule and gets its own share name.
    assert fileglancer_url("/nrs/scicompsoft2/x", SHARES) == \
        f"{FILEGLANCER}/browse/nrs_scicompsoft2/x"


@pytest.mark.unit
def test_the_fallback_rule_reproduces_the_published_names():
    """Off the network the rule must give the same URL the list would, or `--check` flaps."""
    for mount, name in SHARES.items():
        assert fileglancer_url(f"{mount}/a/b", None) == f"{FILEGLANCER}/browse/{name}/a/b"
    assert fileglancer_url("/scratch/orhane/x", None) is None
    assert fileglancer_url("/tmp/x", None) is None
    assert len(FALLBACK_RULES) == 4


@pytest.mark.unit
def test_the_live_share_list_if_reachable_agrees_with_the_rule():
    shares = fetch_shares(timeout=2.0)
    if shares is None:
        pytest.skip("fileglancer not reachable from here")
    for mount, name in SHARES.items():
        if mount in shares:
            assert shares[mount] == name
            assert fileglancer_url(f"{mount}/a", shares) == fileglancer_url(f"{mount}/a", None)


@pytest.mark.unit
def test_artifact_and_checkpoint_directories_come_from_the_record():
    producer = {"artifacts": {"a": "/nrs/x/test/a.zarr", "b": "/nrs/x/test/b.zarr"}, "step": 50000}
    assert artifact_directory(producer) == Path("/nrs/x/test")
    assert artifact_directory({"artifacts": {"only": "/nrs/x/test/a.zarr"}}) == Path("/nrs/x/test")
    assert artifact_directory({"artifacts": {}}) is None
    assert checkpoint_directory(producer, {"run_dir": "/nrs/runs/r"}) == \
        Path("/nrs/runs/r/checkpoints/step_50000")
    assert checkpoint_directory(producer, {"run_dir_missing": "/nrs/runs/gone"}) == \
        Path("/nrs/runs/gone/checkpoints/step_50000")
    assert checkpoint_directory({"checkpoint": "/elsewhere/ckpt", "step": 1}, {}) == \
        Path("/elsewhere/ckpt")
    assert checkpoint_directory({"step": 5}, {}) is None
    assert checkpoint_directory({}, {"run_dir": "/nrs/runs/r"}) is None


@pytest.mark.unit
def test_the_cell_links_what_exists_marks_what_is_gone_and_omits_what_was_never_named():
    present = Path("/nrs/scicompsoft/orhane/present")
    gone = Path("/nrs/scicompsoft/orhane/gone")
    cell = link_cell(
        [("artifacts", present), ("checkpoint", gone), ("other", None)],
        SHARES, missing=lambda p: p == gone,
    )
    assert cell == (f"[artifacts]({FILEGLANCER}/browse/nrs_scicompsoft/orhane/present)"
                    " · checkpoint (missing)")
    assert link_cell([("artifacts", None)], SHARES) == "—"
    # A path on a mount fileglancer does not publish is shown as a path, not dropped.
    assert link_cell([("artifacts", Path("/scratch/x"))], SHARES, missing=lambda p: False) == \
        "artifacts: `/scratch/x`"


@pytest.mark.unit
def test_absence_counts_as_missing_only_where_the_storage_is_mounted(tmp_path):
    from report.links import known_missing, mount_root

    assert mount_root("/nrs/scicompsoft/orhane/x/y.zarr") == Path("/nrs/scicompsoft")
    assert mount_root("/groups/scicompsoft/home/orhane/p") == Path("/groups/scicompsoft/home")
    assert mount_root("/elsewhere/p") == Path("/")
    # A mount this machine does not have: the file is not "missing", it is out of sight.
    assert known_missing("/nrs/no_such_group_here/orhane/x.zarr") is False
    # The root is always mounted, so an absent unpatterned path is missing for real.
    assert known_missing(tmp_path / "gone") is True
    assert known_missing(tmp_path) is False


# ---------------------------------------------------------------------------- viewer links

KEYS = {"/nrs/scicompsoft/orhane/mia-train-scratch": "ARTKEY",
        "/groups/miaai/miaai/lmd-v0.0.1/data": "RAWKEY"}


def _ome_artifact(path: Path, shape=(4, 6, 8), scale=(8.0, 8.0, 8.0),
                  shift=(100.0, 200.0, 300.0)):
    import numpy as np
    import zarr

    group = zarr.open_group(str(path), mode="w", zarr_format=3)
    level = group.create_array(name="s0", shape=shape, dtype="u4")
    level[:] = np.ones(shape, dtype="u4")
    group.attrs.update(kind="instances", background_id=0, ome={"version": "0.5", "multiscales": [{
        "axes": [{"name": a, "type": "space", "unit": "nanometer"} for a in "zyx"],
        "datasets": [{"path": "s0", "coordinateTransformations": [
            {"type": "scale", "scale": list(scale)},
            {"type": "translation", "translation": list(shift)},
        ]}],
    }]})
    return path


@pytest.mark.unit
def test_share_urls_use_the_key_of_the_covering_directory_and_the_real_path(tmp_path):
    url = share_url("/nrs/scicompsoft/orhane/mia-train-scratch/x/test/v.zarr", KEYS)
    assert url == (f"{FILEGLANCER}/files/ARTKEY/nrs/scicompsoft/orhane/mia-train-scratch"
                   "/x/test/v.zarr")
    assert share_url("/groups/miaai/miaai/lmd-v0.0.1/data/s.zarr/raw", KEYS) == \
        f"{FILEGLANCER}/files/RAWKEY/groups/miaai/miaai/lmd-v0.0.1/data/s.zarr/raw"
    assert share_url("/nrs/scicompsoft/orhane/elsewhere/v.zarr", KEYS) is None
    # A symlink is served at its target's path.
    target = tmp_path / "real.zarr"
    target.mkdir()
    link = tmp_path / "link.zarr"
    link.symlink_to(target)
    assert share_url(link, {str(tmp_path): "K"}) == f"{FILEGLANCER}/files/K{target}"


@pytest.mark.unit
def test_the_state_places_three_layers_and_centres_on_the_prediction(tmp_path):
    artifact = _ome_artifact(tmp_path / "v.zarr")
    transform = ome_transform(artifact)
    assert transform == (["z", "y", "x"], [8.0, 8.0, 8.0], [100.0, 200.0, 300.0], [4, 6, 8])
    url = neuroglancer_state("R", "P", "T", transform, "arm", window=(301.0, 1130.0))
    assert url.startswith(NEUROGLANCER)
    import json
    import urllib.parse
    state = json.loads(urllib.parse.unquote(url[len(NEUROGLANCER):]))
    assert [(layer["type"], layer["source"]) for layer in state["layers"]] == [
        ("image", "R/|zarr3:"), ("segmentation", "P/|zarr3:"), ("segmentation", "T/|zarr3:")]
    assert state["layers"][2]["visible"] is False and state["layout"] == "4panel-alt"
    assert state["layers"][0]["shaderControls"] == {"normalized": {"range": [301.0, 1130.0]}}
    assert state["dimensions"] == {"z": [8e-9, "m"], "y": [8e-9, "m"], "x": [8e-9, "m"]}
    # Raised memory budgets travel with every view: at the viewer's 1 GB / 2 GB defaults our
    # single-level 256^3 segmentation chunks do not all fit and show as holes.
    from report.links import GPU_MEMORY_LIMIT, SYSTEM_MEMORY_LIMIT
    assert (state["gpuMemoryLimit"], state["systemMemoryLimit"]) == (
        GPU_MEMORY_LIMIT, SYSTEM_MEMORY_LIMIT) == (4_000_000_000, 8_000_000_000)
    # centre = translation / voxel + shape / 2, in the state's own (voxel) units
    assert state["position"] == pytest.approx([100 / 8 + 2, 200 / 8 + 3, 300 / 8 + 4])
    assert ome_transform(tmp_path / "absent.zarr") is None
    # Side by side: two synchronised viewers, truth visible on the left, labelling on the right.
    side = json.loads(urllib.parse.unquote(
        neuroglancer_state("R", "P", "T", transform, "arm", "side_by_side")[len(NEUROGLANCER):]))
    assert side["layout"] == {"type": "row", "children": [
        {"type": "viewer", "layers": ["raw", "truth"], "layout": "xy"},
        {"type": "viewer", "layers": ["raw", "arm"], "layout": "xy"}]}
    assert side["layers"][2]["visible"] is True
    # Without readable metadata the state has no position, and works all the same.
    plain = json.loads(urllib.parse.unquote(
        neuroglancer_state("R", "P", None, None, "arm")[len(NEUROGLANCER):]))
    assert "position" not in plain and "shaderControls" not in plain["layers"][0]


@pytest.mark.unit
def test_view_entries_need_a_share_over_both_the_raw_store_and_the_artifact(tmp_path):
    artifacts = {"vol": "/nrs/scicompsoft/orhane/mia-train-scratch/x/test/vol.zarr"}
    config = {"volumes": [{"name": "vol", "path": "/groups/miaai/miaai/lmd-v0.0.1/data/s.zarr"}]}
    producer = {"artifacts": artifacts, "kind": "instances"}
    entries = view_entries(producer, {}, config, KEYS, "arm", exists=lambda p: True)
    assert [(e[0], e[3]) for e in entries] == [("vol", False)]
    overlay, side = entries[0][1], entries[0][2]
    assert overlay.startswith(NEUROGLANCER) and side.startswith(NEUROGLANCER)
    assert "RAWKEY" in overlay and "ARTKEY" in overlay and "vol.gt.zarr" in overlay
    assert overlay != side and "unfiltered" not in overlay
    # Missing artifact, uncovered raw store, or no keys at all: no entry, no error.
    assert view_entries(producer, {}, config, KEYS, "arm", exists=lambda p: False) == []
    assert view_entries(producer, {}, config, {}, "arm", exists=lambda p: True) == []
    assert view_entries(producer, {}, {"volumes": []}, KEYS, "arm") == []


@pytest.mark.unit
def test_a_task_that_scored_the_stores_labels_shows_them_as_the_truth():
    """Truth read from the store is what the row was scored against, so the view shows that array.

    Even when the producer left a `<volume>.gt.zarr` beside its artifact: that file is not what the
    row was scored on, and a third party's may carry no geometry. A task that scored resampled
    truth (`instances_resampled`) shows that `.gt.zarr`, and none without it.
    """
    import json
    import urllib.parse

    artifacts = {"vol": "/nrs/scicompsoft/orhane/mia-train-scratch/x/test/vol.zarr"}
    volume = {"name": "vol", "path": "/groups/miaai/miaai/lmd-v0.0.1/data/s.zarr",
              "label_key": "labels/seg"}
    producer = {"artifacts": artifacts, "kind": "instances"}

    def layers(truth_kind: str, truth_artifact: bool) -> dict:
        config = {"volumes": [volume],
                  "task": {"name": "instance_seg", "kwargs": {"truth_kind": truth_kind}}}
        (entry,) = view_entries(producer, {}, config, KEYS, "arm",
                                exists=lambda p: truth_artifact or not str(p).endswith(".gt.zarr"))
        state = json.loads(urllib.parse.unquote(entry[1][len(NEUROGLANCER):]))
        return {layer["name"]: layer for layer in state["layers"]}

    for truth_artifact in (False, True):
        assert "s.zarr/labels/seg/" in layers("instances", truth_artifact)["truth"]["source"]
    assert "vol.gt.zarr" in layers("instances_resampled", truth_artifact=True)["truth"]["source"]
    assert "truth" not in layers("instances_resampled", truth_artifact=False)


@pytest.mark.unit
def test_a_zarr_v2_store_is_opened_as_zarr_v2():
    """A crop read from CellMap's own tree is zarr v2: its raw image and its labels need the
    `zarr2` source form, while the prediction, which a producer wrote, stays zarr v3. The record
    says so only for such a volume."""
    import json
    import urllib.parse

    from config import _volume_record
    from tasks.base import Volume

    store = Path("/groups/miaai/miaai/lmd-v0.0.1/data/s.zarr")
    assert "format" not in _volume_record(Volume(name="vol", path=store))
    volume = _volume_record(Volume(name="vol", path=store, label_key="labels/seg",
                                   format="zarr2"))
    assert volume["format"] == "zarr2"
    artifacts = {"vol": "/nrs/scicompsoft/orhane/mia-train-scratch/x/test/vol.zarr"}
    config = {"volumes": [volume], "task": {"name": "semantic_seg"}}
    producer = {"artifacts": artifacts, "kind": "class_labels"}
    (entry,) = view_entries(producer, {}, config, KEYS, "arm", exists=lambda p: True)
    for url in entry[1:3]:
        state = json.loads(urllib.parse.unquote(url[len(NEUROGLANCER):]))
        sources = {layer["name"]: layer["source"] for layer in state["layers"]}
        assert sources["raw"].endswith("s.zarr/raw/|zarr2:")
        assert sources["truth"].endswith("s.zarr/labels/seg/|zarr2:")
        assert sources["arm"].endswith("vol.zarr/|zarr3:")


@pytest.mark.unit
def test_each_volume_shows_the_image_its_own_artifact_names(tmp_path):
    """A record keeps one artifact's attributes, but a task's volumes need not name their image
    alike: a crop read from CellMap's own tree has it at `recon-1/em/fibsem-uint8`, an lmd store
    at `raw`. Each view takes the `source_image_key` of its volume's own artifact; the record's
    value stands in for an artifact that names none, and `raw` when the record names none."""
    import json
    import urllib.parse

    import zarr

    def artifact(name: str, image_key: str | None) -> str:
        path = _ome_artifact(tmp_path / f"{name}.zarr")
        if image_key:
            zarr.open_group(str(path), mode="r+").attrs["source_image_key"] = image_key
        return str(path)

    data = "/groups/miaai/miaai/lmd-v0.0.1/data"
    config = {"volumes": [{"name": "lmd", "path": f"{data}/a.zarr"},
                          {"name": "tree", "path": f"{data}/b.zarr", "format": "zarr2"},
                          {"name": "silent", "path": f"{data}/c.zarr"}]}
    artifacts = {"lmd": artifact("lmd", "raw"),
                 "tree": artifact("tree", "recon-1/em/fibsem-uint8"),
                 "silent": artifact("silent", None)}
    keys = {**KEYS, str(tmp_path.resolve()): "TMPKEY"}

    def raw_sources(record_key: str | None) -> dict[str, str]:
        producer = {"artifacts": artifacts, "kind": "instances",
                    "artifact_attrs": {"source_image_key": record_key} if record_key else {}}
        found = {}
        for volume, overlay, side, _ in view_entries(producer, {}, config, keys, "arm"):
            (found[volume],) = {
                layer["source"]
                for url in (overlay, side)
                for layer in json.loads(urllib.parse.unquote(url[len(NEUROGLANCER):]))["layers"]
                if layer["name"] == "raw"
            }
        return found

    sources = raw_sources("raw")                 # the record's artifact is an lmd crop's
    assert sources["lmd"].endswith("a.zarr/raw/|zarr3:")
    assert sources["tree"].endswith("b.zarr/recon-1/em/fibsem-uint8/|zarr2:")
    assert sources["silent"].endswith("c.zarr/raw/|zarr3:")
    sources = raw_sources("em/s0")               # the record's artifact names another image
    assert sources["lmd"].endswith("a.zarr/raw/|zarr3:")
    assert sources["tree"].endswith("b.zarr/recon-1/em/fibsem-uint8/|zarr2:")
    assert sources["silent"].endswith("c.zarr/em/s0/|zarr3:")
    assert raw_sources(None)["silent"].endswith("c.zarr/raw/|zarr3:")


@pytest.mark.unit
def test_a_pinned_frame_opens_on_that_frame(tmp_path):
    """One frame of a time series: both views declare the store's time axis and sit on the frame.

    The raw layer is the whole series (t, c, z, y, x) while the prediction is the frame alone, so a
    view placed only in z, y and x would open on whatever frame the viewer picks.
    """
    import json
    import urllib.parse

    store = tmp_path / "ts.zarr"
    (store / "raw").mkdir(parents=True)
    axes = [{"name": "t", "type": "time", "unit": "millisecond"}, {"name": "c", "type": "channel"}]
    axes += [{"name": a, "type": "space", "unit": "nanometer"} for a in "zyx"]
    raw_scale = {"type": "scale", "scale": [1.0, 1.0, 200.0, 108.0, 108.0]}
    (store / "raw" / "zarr.json").write_text(json.dumps({"attributes": {"ome": {"multiscales": [
        {"axes": axes, "datasets": [{"path": "s0", "coordinateTransformations": [raw_scale]}]}]}}}))
    prediction = tmp_path / "artifacts" / "frame.zarr"
    (prediction / "s0").mkdir(parents=True)
    (prediction / "zarr.json").write_text(json.dumps({"attributes": {"ome": {"multiscales": [{
        "axes": [{"name": a, "type": "space"} for a in "zyx"],
        "datasets": [{"path": "s0", "coordinateTransformations": [
            {"type": "scale", "scale": [200.0, 108.0, 108.0]},
            {"type": "translation", "translation": [0.0, 0.0, 0.0]}]}]}]}}}))
    (prediction / "s0" / "zarr.json").write_text(json.dumps({"shape": [152, 508, 1466]}))
    producer = {"artifacts": {"frame": str(prediction)}, "kind": "instances"}
    keys = {str(tmp_path.resolve()): "KEY"}

    pinned = {"volumes": [{"name": "frame", "path": str(store), "fixed_axes": {"t": 10}}]}
    (entry,) = view_entries(producer, {}, pinned, keys, "arm")
    for url in entry[1:3]:
        state = json.loads(urllib.parse.unquote(url[len(NEUROGLANCER):]))
        assert list(state["dimensions"]) == ["z", "y", "x", "t"]
        assert state["dimensions"]["t"] == [0.001, "s"]       # 1 ms per frame, as the store says
        assert state["position"][3] == 10.0
    # An ordinary volume is placed in z, y and x only, as before.
    plain = {"volumes": [{"name": "frame", "path": str(store)}]}
    (entry,) = view_entries(producer, {}, plain, keys, "arm")
    state = json.loads(urllib.parse.unquote(entry[1][len(NEUROGLANCER):]))
    assert list(state["dimensions"]) == ["z", "y", "x"] and len(state["position"]) == 3


@pytest.mark.unit
def test_views_show_the_scored_labelling_when_the_record_names_one():
    import json
    import urllib.parse

    artifacts = {"vol": "/nrs/scicompsoft/orhane/mia-train-scratch/x/test/vol.zarr"}
    scored = {"vol": "/nrs/scicompsoft/orhane/mia-train-scratch/x/scored/vol.zarr"}
    config = {"volumes": [{"name": "vol", "path": "/groups/miaai/miaai/lmd-v0.0.1/data/s.zarr"}]}
    producer = {"artifacts": artifacts, "kind": "instances"}
    (entry,) = view_entries(producer, {"scored_artifacts": scored}, config, KEYS, "arm",
                            exists=lambda p: True)
    assert entry[3] is True
    state = json.loads(urllib.parse.unquote(entry[1][len(NEUROGLANCER):]))
    by_name = {layer["name"]: layer for layer in state["layers"]}
    assert "x/scored/vol.zarr" in by_name["arm"]["source"]
    assert "x/test/vol.zarr" in by_name["unfiltered"]["source"]
    assert by_name["unfiltered"]["visible"] is False
    # Affinities are not a segmentation layer, so no hidden unfiltered layer for those rows.
    (entry,) = view_entries({**producer, "kind": "affinity"}, {"scored_artifacts": scored},
                            config, KEYS, "arm", exists=lambda p: True)
    assert "unfiltered" not in entry[1]
    # Nor for identity rows: their scored copy is the submitted labelling itself -- also when the
    # fit chose no add-on...
    for params in ({}, {"min_size": 0}, {"min_size": 0, "fill_distance": 0}):
        (entry,) = view_entries(producer, {"name": "identity", "params": params,
                                           "scored_artifacts": scored},
                                config, KEYS, "arm", exists=lambda p: True)
        assert "unfiltered" not in entry[1] and "x/scored/vol.zarr" in entry[1], params
    # ...but not once a size filter or a fill changed it: then it shows what they removed or added.
    for params in ({"min_size": 500}, {"min_size": 0, "fill_distance": 2}):
        (entry,) = view_entries(producer, {"name": "identity", "params": params,
                                           "scored_artifacts": scored},
                                config, KEYS, "arm", exists=lambda p: True)
        assert "unfiltered" in entry[1] and "x/test/vol.zarr" in entry[1], params
    # A scored copy that was deleted falls back to the producer's output.
    (entry,) = view_entries(producer, {"scored_artifacts": scored}, config, KEYS, "arm",
                            exists=lambda p: "scored" not in str(p))
    assert entry[3] is False


@pytest.mark.unit
def test_share_keys_come_from_the_untracked_file(tmp_path):
    assert load_share_keys(tmp_path / "none.json") == {}
    (tmp_path / "k.json").write_text('{"shares": {"/a/b/": "K1"}}')
    assert load_share_keys(tmp_path / "k.json") == {"/a/b": "K1"}


@pytest.mark.unit
def test_html_views_page_has_clickable_links_in_leaderboard_order(tmp_path):
    from report.leaderboard import render_views
    from report.record import Submission

    def submission(label, value, artifact):
        return Submission(
            task_name="t", producer={"artifacts": {"vol": artifact}}, scores={},
            ranking={"metric": "m", "key": "k", "value": value, "higher_is_better": True},
            postprocess={}, region={},
            config={"volumes": [
                {"name": "vol", "path": "/groups/miaai/miaai/lmd-v0.0.1/data/s.zarr"}]},
            label=label,
        )

    from report.links import record_views

    covered = _ome_artifact(tmp_path / "vol.zarr")
    keys = {**KEYS, str(tmp_path): "TMPKEY"}
    rows = [submission("worse", 0.1, str(covered)), submission("better", 0.9, str(covered))]
    for row in rows:                       # what `mia-evals score` stores, given these keys
        row.views = record_views(row.producer, row.postprocess, row.config, keys, row.label)
    page = render_views("t", rows)
    assert page is not None and page.startswith("<!doctype html>")
    assert page.index("<h2>1. better</h2>") < page.index("<h2>2. worse</h2>")
    assert page.count('<a href="https://fileglancer.int.janelia.org/neuroglancer/#!') == 4
    assert "missing" not in page.split("<h2>")[1]
    assert "&amp;" not in page.split("<h2>")[0]          # header text is plain
    assert render_views("t", []) is None

    # A record scored without keys carries no links, and the page says so instead of guessing.
    bare = submission("bare", 0.5, str(covered))
    page = render_views("t", [bare])
    assert "<i>missing</i>" in page and "neuroglancer/#!" not in page


@pytest.mark.unit
def test_views_dir_task_placeholder_puts_each_page_in_its_task_directory(tmp_path):
    """`{task}` in `views_dir` expands per task: the /nrs layout keeps every task's files under
    mia-evals/<task>/, its HTML views page included."""
    import json

    from report.leaderboard import write_views
    from report.record import Submission

    covered = _ome_artifact(tmp_path / "vol.zarr")
    (tmp_path / "fileglancer_shares.json").write_text(json.dumps({
        "shares": {**KEYS, str(tmp_path): "TMPKEY"},
        "views_dir": str(tmp_path / "mia-evals" / "{task}" / "views"),
    }))
    row = Submission(
        task_name="t1", producer={"artifacts": {"vol": str(covered)}}, scores={},
        ranking={"metric": "m", "key": "k", "value": 1.0, "higher_is_better": True},
        postprocess={}, region={},
        config={"volumes": [{"name": "vol", "path": "/groups/miaai/miaai/lmd-v0.0.1/data/s.zarr"}]},
        label="row",
    )
    url = write_views(tmp_path, "t1", [row])
    page = tmp_path / "mia-evals" / "t1" / "views" / "t1.html"
    assert page.is_file()
    assert url is not None and url.endswith("/mia-evals/t1/views/t1.html")


@pytest.mark.unit
def test_the_task_page_links_its_views_page_and_check_agrees(tmp_path):
    """The table links the views page through the data link that serves it, once it exists, so
    `--check` renders the same text `leaderboard` wrote; without a page there is no link."""
    import json

    from report import leaderboard
    from report.record import Submission

    covered = _ome_artifact(tmp_path / "vol.zarr")
    (tmp_path / "fileglancer_shares.json").write_text(json.dumps({
        "shares": {**KEYS, str(tmp_path): "TMPKEY"},
        "views_dir": str(tmp_path / "mia-evals" / "{task}" / "views"),
    }))
    Submission(
        task_name="t1", producer={"artifacts": {"vol": str(covered)}},
        scores={"m": {"k": 1.0}},
        ranking={"metric": "m", "key": "k", "value": 1.0, "higher_is_better": True},
        postprocess={"describe": "identity"}, region={},
        config={"volumes": [{"name": "vol", "path": "/groups/miaai/miaai/lmd-v0.0.1/data/s.zarr"}]},
        label="row",
    ).write(tmp_path)

    output, _index, _page = leaderboard.write(tmp_path, "t1")  # task page, index, html page
    text = output.read_text()
    assert (tmp_path / "mia-evals" / "t1" / "views" / "t1.html").is_file()
    assert "[neuroglancer views for every row below](https://fileglancer.int.janelia.org/files/TMPKEY/" in text
    assert "/mia-evals/t1/views/t1.html)" in text
    assert leaderboard.check(tmp_path, "t1") == []

    # Without the key file (anyone else's machine) the page cannot be rewritten, but the link the
    # committed table already carries is kept, so rendering and --check agree everywhere.
    (tmp_path / "fileglancer_shares.json").unlink()
    leaderboard.write(tmp_path, "t1")
    assert "[neuroglancer views for every row below](https://fileglancer.int.janelia.org/files/TMPKEY/" in output.read_text()
    assert leaderboard.check(tmp_path, "t1") == []


@pytest.mark.unit
def test_html_page_is_written_checked_and_notices_staleness(tmp_path):
    """`write` then `check` agree; a changed page or a new record makes the page stale; the page
    has a model column, lists the task, and shows that list unless the #hash names a task."""
    from report import leaderboard
    from report.record import Submission

    def add(label, value):
        Submission(
            task_name="t1", producer={}, scores={"m": {"k": value}},
            ranking={"metric": "m", "key": "k", "value": value, "higher_is_better": True},
            postprocess={"describe": "identity"}, region={}, config={}, label=label,
        ).write(tmp_path)

    add("a", 1.0)
    leaderboard.write(tmp_path)
    page = tmp_path / "index.html"
    assert "<td" in page.read_text()
    assert "<th>model</th>" in page.read_text()
    assert '<a href="#t1">' in page.read_text()
    assert 'classList.toggle("board", board)' in page.read_text()
    assert "sections[0].id" not in page.read_text()      # no falling back to the first task
    assert leaderboard.check(tmp_path) == []

    page.write_text(page.read_text() + " ")
    assert leaderboard.check(tmp_path) == [page]
    leaderboard.write(tmp_path)
    add("b", 2.0)
    assert page in leaderboard.check(tmp_path)


@pytest.mark.unit
def test_refresh_views_fills_records_from_the_local_keys(tmp_path):
    """Records scored without keys (or before links were stored) gain links where this machine's
    keys cover their artifacts; nothing is removed where they do not."""
    import json

    from report import leaderboard
    from report.record import Submission, load_record

    covered = _ome_artifact(tmp_path / "vol.zarr")
    row = Submission(
        task_name="t1", producer={"artifacts": {"vol": str(covered)}}, scores={"m": {"k": 1.0}},
        ranking={"metric": "m", "key": "k", "value": 1.0, "higher_is_better": True},
        postprocess={"describe": "identity"}, region={},
        config={"volumes": [{"name": "vol", "path": "/groups/miaai/miaai/lmd-v0.0.1/data/s.zarr"}]},
        label="row",
    )
    path = row.write(tmp_path)
    assert load_record(path).views == {}
    assert leaderboard.refresh_views(tmp_path) == []          # no key file: nothing to do

    (tmp_path / "fileglancer_shares.json").write_text(json.dumps({
        "shares": {**KEYS, str(tmp_path): "TMPKEY"},
        "views_dir": str(tmp_path / "views"),
    }))
    assert leaderboard.refresh_views(tmp_path) == [path]
    views = load_record(path).views
    assert set(views) == {"vol"} and views["vol"]["shows"] == "before size filter"
    assert views["vol"]["overlay"].startswith("https://fileglancer.int.janelia.org/neuroglancer/#!")
    assert leaderboard.refresh_views(tmp_path) == []          # already current: not rewritten


SEMANTIC_CLASSES = {"ecs": [1], "mito_mem": [3], "mito_lum": [4], "mito": [3, 4, 50],
                    "cell": [3, 4, 50, 60]}


def _semantic_config(task: str = "semantic_seg") -> dict:
    return {"task_name": "t1", "task": {"name": task, "kwargs": {}},
            "metric_kwargs": {"semantic": {"classes": SEMANTIC_CLASSES}},
            "volumes": [{"name": "vol", "path": "/groups/miaai/miaai/lmd-v0.0.1/data/s.zarr",
                         "label_key": "labels/all"}]}


@pytest.mark.unit
def test_a_composites_own_id_is_named_after_the_smallest_class_holding_it():
    from report.links import class_names, segment_properties

    assert class_names(SEMANTIC_CLASSES) == {1: "ecs", 3: "mito_mem", 4: "mito_lum", 50: "mito",
                                             60: "cell"}
    info = segment_properties(SEMANTIC_CLASSES)
    assert info["@type"] == "neuroglancer_segment_properties"
    assert info["inline"] == {"ids": ["1", "3", "4", "50", "60"], "properties": [
        {"id": "label", "type": "label",
         "values": ["ecs", "mito_mem", "mito_lum", "mito", "cell"]}]}


@pytest.mark.unit
def test_a_semantic_rows_layers_share_one_colour_per_class_and_its_names():
    """Prediction and truth draw a class alike, an organelle's parts in one hue, and both read the
    task's class names; any other task's layers stay plain."""
    import colorsys
    import json
    import urllib.parse

    from report.links import class_colors

    artifacts = {"vol": "/nrs/scicompsoft/orhane/mia-train-scratch/x/test/vol.zarr"}
    names = "https://fileglancer.int.janelia.org/files/K/nrs/x/views/segment_properties"
    no_gt = lambda p: not str(p).endswith(".gt.zarr")  # noqa: E731
    (entry,) = view_entries({"artifacts": artifacts, "kind": "class_labels"}, {},
                            _semantic_config(), KEYS, "arm", exists=no_gt, properties=names)
    for url in entry[1:3]:
        state = json.loads(urllib.parse.unquote(url[len(NEUROGLANCER):]))
        segmentation = [layer for layer in state["layers"] if layer["type"] == "segmentation"]
        assert [layer["name"] for layer in segmentation] == ["arm", "truth"]
        for layer in segmentation:
            assert layer["source"][1] == f"{names}/|neuroglancer-precomputed:"
            assert layer["segmentColors"] == segmentation[0]["segmentColors"]
    colors = class_colors(SEMANTIC_CLASSES)
    assert set(colors) == {1, 3, 4, 50, 60} and len(set(colors.values())) == 5
    hue = {i: colorsys.rgb_to_hls(*(int(c[k:k + 2], 16) / 255 for k in (1, 3, 5)))[0]
           for i, c in colors.items()}
    assert hue[3] == pytest.approx(hue[4], abs=0.01) and hue[3] == pytest.approx(hue[50], abs=0.01)
    assert abs(hue[3] - hue[1]) > 0.05 and abs(hue[3] - hue[60]) > 0.05

    (entry,) = view_entries({"artifacts": artifacts, "kind": "instances"}, {},
                            _semantic_config("instance_seg"), KEYS, "arm", exists=no_gt,
                            properties=names)
    state = json.loads(urllib.parse.unquote(entry[1][len(NEUROGLANCER):]))
    assert all("segmentColors" not in layer and isinstance(layer["source"], str)
               for layer in state["layers"])


@pytest.mark.unit
def test_a_semantic_task_writes_its_class_names_where_its_views_read_them(tmp_path):
    import json
    import urllib.parse

    from report.leaderboard import write_views
    from report.links import record_views, segment_properties_dir
    from report.record import Submission

    covered = _ome_artifact(tmp_path / "vol.zarr")
    views_dir = tmp_path / "mia-evals" / "{task}" / "views"
    keys = {**KEYS, str(tmp_path): "TMPKEY"}
    (tmp_path / "fileglancer_shares.json").write_text(json.dumps(
        {"shares": keys, "views_dir": str(views_dir)}))
    producer = {"artifacts": {"vol": str(covered)}, "kind": "class_labels"}
    views = record_views(producer, {}, _semantic_config(), keys, "row", views_dir)
    row = Submission(
        task_name="t1", producer=producer, scores={},
        ranking={"metric": "m", "key": "k", "value": 1.0, "higher_is_better": True},
        postprocess={}, region={}, config=_semantic_config(), label="row", views=views,
    )
    write_views(tmp_path, "t1", [row])
    info = segment_properties_dir(views_dir, "t1") / "info"
    assert info.parent == tmp_path / "mia-evals" / "t1" / "views" / "segment_properties"
    assert json.loads(info.read_text())["inline"]["ids"] == ["1", "3", "4", "50", "60"]
    state = json.loads(urllib.parse.unquote(views["vol"]["overlay"].split("#!", 1)[1]))
    assert state["layers"][1]["source"][1] == (
        f"https://fileglancer.int.janelia.org/files/TMPKEY/{str(info.parent).lstrip('/')}"
        "/|neuroglancer-precomputed:")

"""The README table and the HTML page show one leaderboard: `table.build`, written twice.

Both renderings are read back -- the markdown by its lines, the page by an HTML parser -- into the
same plain content (preamble, regions, headers, runs, cell text, link entries, stages) and
compared, so a renderer that shows something the other does not fails here, whoever adds it.
Highlighting, sorting, folding, the list of benchmarks (test_page_index.py), the glossary and the
list of fit crops are the page's own and are not compared.

A run reads the same in both as `{"run", "rows", "best", "details"}`: the cells that describe it,
its entries without those cells, which entry is marked as its best, and the lines of its panel.
The README writes the run's cells on its first row and the page on the run's own line, which
repeats the best entry.
"""
from __future__ import annotations

import re
from dataclasses import replace
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest

from report import leaderboard, page
from report.common import views_link
from report.record import Submission, load_task, task_names
from report.table import (
    FIT_LABEL,
    LINKS_NOTE,
    MIXED_REGIONS,
    NO_RECORDS,
    REGION_LABEL,
    RUNS_LABEL,
    TaskTable,
    build,
)

ROOT = Path(__file__).resolve().parents[2] / "leaderboard"
LINK = re.compile(r"\[(?P<name>[^\]]+)\]\((?P<url>[^)]+)\)")
PLAIN_MIXED = MIXED_REGIONS.replace("**", "")
#: The headers of the columns that describe a run (`table.RUN_KINDS`).
RUN_HEADERS = ("#", "model", "pretraining")


def _content() -> dict[str, Any]:
    return {"note": False, "views": None, "mixed": False, "empty": False, "groups": []}


def _markdown_links(text: str) -> tuple[tuple[str, str | None], ...]:
    if text == "—":
        return ()
    entries = []
    for part in text.split(" · "):
        match = LINK.fullmatch(part)
        entries.append((match["name"], match["url"]) if match else (part.replace("`", ""), None))
    return tuple(entries)


def _split(headers: list[str], cells: list[Any]) -> tuple[list[Any], list[Any]]:
    """A row's cells as (the run's, the entry's)."""
    run = [c for h, c in zip(headers, cells, strict=True) if h in RUN_HEADERS]
    return run, [c for h, c in zip(headers, cells, strict=True) if h not in RUN_HEADERS]


def read_markdown(text: str) -> dict[str, Any]:
    """A task's README.md as plain content."""
    out = _content()
    listing = False                     # inside a group's list of runs
    for line in text.splitlines():
        if line == LINKS_NOTE:
            out["note"] = True
        elif line == NO_RECORDS:
            out["empty"] = True
        elif line.startswith("**Views:** "):
            out["views"] = LINK.search(line)["url"]
        elif line.startswith("> "):
            out["mixed"] = line[2:].replace("**", "") == PLAIN_MIXED
        elif line.startswith(f"**{REGION_LABEL}** "):
            out["groups"].append({"region": line.split("** ", 1)[1], "headers": [], "blocks": []})
            listing = False
        elif line == f"**{RUNS_LABEL}**":
            listing = True
        elif listing and line.startswith("- **"):
            rank = line[4:].split(". ", 1)[0]
            block = next(b for b in out["groups"][-1]["blocks"] if b["run"][0] == rank)
            assert line == f"- **{rank}. {block['run'][1]}**"
        elif listing and line.startswith("  - "):
            block["details"].append(line[4:])
        elif line.startswith("| "):
            group = out["groups"][-1]
            cells: list[Any] = [c.replace("\\|", "|") for c in line[2:-2].split(" | ")]
            if not group["headers"]:
                group["headers"] = cells
                continue
            headers = group["headers"]
            ranked = next(j for j, h in enumerate(headers) if "." in h)     # the ranking metric
            best = cells[ranked].startswith("**")
            cells[ranked] = cells[ranked].strip("*")
            at = headers.index("links")
            cells[at] = _markdown_links(cells[at])
            run, entry = _split(headers, cells)
            if run[0]:                  # a rank: the run's first row
                group["blocks"].append({"run": run, "rows": [], "best": None, "details": []})
            else:
                assert not any(run), line
            block = group["blocks"][-1]
            if best:
                block["best"] = len(block["rows"])
            block["rows"].append(entry)
    return out


class PageReader(HTMLParser):
    """Each `<section>` of the page as the plain content `read_markdown` gives a README."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.sections: dict[str, dict[str, Any]] = {}
        self.section: dict[str, Any] | None = None
        self.text: list[str] | None = None        # the element being read, and what it is
        self.reading = ""
        self.closes = ""
        self.listing = ""                         # inside the list of test ("region") or fit crops
        self.row: list[Any] | None = None         # the table row being read, and what it is
        self.row_kind = ""
        self.own: list[Any] = []                  # the run's own line, entry cells only
        self.cell: list[str] | None = None
        self.skip = False                         # inside the count beside a run's name
        self.entries: list[tuple[str, str | None]] = []
        self.entry: tuple[list[str], str | None] | None = None
        self.entry_closes = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        classes = (a.get("class") or "").split()
        name = classes[0] if classes else ""
        if tag == "section":
            self.section = self.sections[str(a["id"])] = _content()
        elif self.section is None:
            return
        elif tag == "p" and name in ("note", "views", "mixed", "empty"):
            self.text, self.reading, self.closes = [], name, "p"
        elif tag == "a" and self.reading == "views":
            self.section["views"] = a["href"]
        elif tag == "table":
            self.section["groups"].append({"region": [], "headers": [], "blocks": []})
        elif tag == "details" and name in ("region", "fit"):
            self.listing = name
        elif tag == "tbody":
            assert name == "block"
            self.section["groups"][-1]["blocks"].append(
                {"run": [], "rows": [], "best": None, "details": []})
        elif tag == "li":
            self.text, self.closes = [], "li"
            self.reading = "detail" if self.row_kind == "more" else self.listing
        elif tag == "th":
            self.text, self.reading, self.closes = [], "header", "th"
        elif tag == "tr" and name in ("sum", "entry", "more"):
            self.row, self.row_kind = [], name
            if "top" in classes:
                block = self.section["groups"][-1]["blocks"][-1]
                block["best"] = len(block["rows"])
        elif tag == "td" and self.row_kind != "more":
            self.cell, self.entries = [], []
        elif self.cell is not None and name == "count":
            self.skip = True
        elif self.cell is not None and name in ("chip", "missing", "nolink"):
            self.entry, self.entry_closes = ([], a.get("href")), tag

    def handle_data(self, data: str) -> None:
        if self.skip:
            return
        for sink in (self.text, self.cell, self.entry[0] if self.entry else None):
            if sink is not None:
                sink.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self.section is None:
            return
        if self.skip and tag == "span":
            self.skip = False
        elif self.entry is not None and tag == self.entry_closes:
            self.entries.append(("".join(self.entry[0]), self.entry[1]))
            self.entry = None
        elif self.cell is not None and tag == "td":
            assert self.row is not None
            links = self.section["groups"][-1]["headers"][len(self.row)] == "links"
            self.row.append(tuple(self.entries) if links else "".join(self.cell))
            self.cell = None
        elif self.row is not None and tag == "tr":
            group = self.section["groups"][-1]
            block = group["blocks"][-1]
            if self.row_kind == "sum":
                block["run"], self.own = _split(group["headers"], self.row)
            elif self.row_kind == "entry":
                run, entry = _split(group["headers"], self.row)
                assert not any(run), self.row
                block["rows"].append(entry)
            self.row, self.row_kind = None, ""
        elif tag == "tbody":
            # The run's own line repeats its best entry; a run of one entry is that line alone.
            block = self.section["groups"][-1]["blocks"][-1]
            if not block["rows"]:
                block["rows"].append(self.own)
            assert self.own == block["rows"][block["best"] or 0], block["run"]
        elif self.text is not None and tag == self.closes:
            text, reading = "".join(self.text), self.reading
            self.text, self.reading = None, ""
            if reading == "note":
                self.section["note"] = text == LINKS_NOTE
            elif reading == "empty":
                self.section["empty"] = text == NO_RECORDS
            elif reading == "mixed":
                self.section["mixed"] = text == PLAIN_MIXED
            elif reading == "region":
                self.section["groups"][-1]["region"].append(text)
            elif reading == "detail":
                self.section["groups"][-1]["blocks"][-1]["details"].append(text)
            elif reading == "header":
                self.section["groups"][-1]["headers"].append(text)
        elif tag == "details":
            self.listing = ""
        elif tag == "section":
            for group in self.section["groups"]:
                group["region"] = "; ".join(group["region"])
            self.section = None


def read_page(html: str) -> dict[str, dict[str, Any]]:
    """Every task section of a rendered page, by task name, as plain content."""
    reader = PageReader()
    reader.feed(html)
    reader.close()
    return reader.sections


@pytest.mark.unit
def test_every_task_reads_the_same_in_its_readme_and_on_the_page():
    names = task_names(ROOT)
    sections = read_page(page.render_page(ROOT))
    assert names and sorted(sections) == names
    for name in names:
        readme = leaderboard.render_task(name, load_task(ROOT, name), views_link(ROOT, name))
        content = read_markdown(readme)
        assert content["note"] and content["groups"], name
        assert content == sections[name], name


def _row(label: str, value: float, *, shape: int = 4, truth: str = "instances",
         artifact: str | None = None, run_dir: str | None = None,
         voi_split: float | None = 0.5) -> Submission:
    return Submission(
        task_name="t", producer={"artifacts": {"v": artifact} if artifact else {}, "step": 5},
        scores={"voxel_instance": {"pq": value, "voi_merge": 0.1, "voi_split": voi_split}},
        ranking={"metric": "voxel_instance", "key": "pq", "value": value, "higher_is_better": True},
        postprocess={"describe": "mws(min_size=10)"},
        region={"volumes": {"v": {"origin": [0, 0, 0], "shape": [shape] * 3,
                                  "whole_region": False}}},
        config={"task": {"kwargs": {"truth_kind": truth}}},
        provenance={"run_dir": run_dir} if run_dir else {},
        label=label,
    )


@pytest.mark.unit
def test_links_truth_regions_and_missing_values_read_the_same_in_both():
    """A served link, a path nothing serves, a deleted target, a missing value, the truth column
    and a second region, each as the README shows it and as the page does."""
    rows = [
        _row("a", 0.5, artifact="/nrs/scicompsoft/x/a/v.zarr", run_dir="/nrs/scicompsoft/x/run"),
        _row("b", 0.7, artifact="/scratch/b/v.zarr", truth="instances_resampled", voi_split=None),
        _row("c", 0.6, shape=8, artifact="/nrs/scicompsoft/x/c/v.zarr"),
    ]
    # The links name the artifacts' directory; c's is the deleted one.
    table = build("t", rows, "https://example.org/t.html", None,
                  missing=lambda path: str(path).endswith("/c"))
    content = read_markdown(leaderboard.markdown(table))
    assert content == read_page(page.section(table))["t"]

    assert content["mixed"] and content["views"] == "https://example.org/t.html"
    first, second = content["groups"]
    # How a row was scored comes before its numbers: postprocess and truth, then the metrics.
    assert first["headers"] == ["#", "model", "pretraining", "step", "links", "postprocess",
                                "truth", "voxel_instance.pq", "voxel_instance.voi_merge",
                                "voxel_instance.voi_split"]
    assert [block["run"] for block in first["blocks"]] == [["1", "b", "—"], ["2", "a", "—"]]
    b, a = (block["rows"][0] for block in first["blocks"])      # step, links, postprocess, ...
    assert b[1] == (("artifacts: /scratch/b", None),) and b[-1] == "—"
    assert [name for name, _ in a[1]] == ["artifacts", "checkpoint"]
    assert all(url and url.startswith("https://") for _, url in a[1])
    assert second["blocks"][0]["rows"][0][1] == (("artifacts (missing)", None),)

    # The page's highlight follows each metric's own direction: pq up, voi_split down.
    group = table.groups[0]
    at = {column.header: j for j, column in enumerate(group.columns)}
    assert [r.cells[at["voxel_instance.pq"]].best for r in group.rows] == [True, False]
    assert [r.cells[at["voxel_instance.voi_split"]].best for r in group.rows] == [False, True]


def _entry(run: str, step: int | None, value: float, *, route: str = "mws",
           lineage: list[dict[str, Any]] | None = None,
           attrs: dict[str, Any] | None = None) -> Submission:
    """One checkpoint of `run`, scored through `route`."""
    return Submission(
        task_name="t", producer={"run": run, "step": step, "artifact_attrs": attrs or {}},
        scores={"voxel_instance": {"pq": value}},
        ranking={"metric": "voxel_instance", "key": "pq", "value": value, "higher_is_better": True},
        postprocess={"name": route, "describe": route},
        region={"volumes": {"v": {"origin": [0, 0, 0], "shape": [4, 4, 4], "whole_region": True}}},
        config={}, provenance={"lineage": lineage} if lineage else {}, route=route,
    )


def _steps(block: dict[str, Any]) -> list[str]:
    return [row[0] for row in block["rows"]]


@pytest.mark.unit
def test_a_runs_entries_sit_together_in_step_order_and_its_best_one_ranks_it():
    """Three runs whose checkpoints interleave by score. Each run is one block, ranked by its best
    entry; the entries follow in step order, and the best one of several is the marked one."""
    rows = [
        _entry("early", 3000, 0.50), _entry("early", 1000, 0.30), _entry("early", 2000, 0.60),
        _entry("late", 1000, 0.40), _entry("late", 2000, 0.55),
        _entry("solo", 250000, 0.58),
    ]
    table = build("t", rows, None, None)
    content = read_markdown(leaderboard.markdown(table))
    assert content == read_page(page.section(table))["t"]

    blocks = content["groups"][0]["blocks"]
    assert [block["run"] for block in blocks] == [
        ["1", "early", "—"], ["2", "solo", "—"], ["3", "late", "—"]]
    assert [_steps(block) for block in blocks] == [["1k", "2k", "3k"], ["250k"], ["1k", "2k"]]
    assert [block["best"] for block in blocks] == [1, None, 1]    # a run of one marks nothing
    readme = leaderboard.markdown(table)
    assert "| 1 | early | — | 1k | — | mws | 0.3000 |" in readme
    assert "|  |  |  | 2k | — | mws | **0.6000** |" in readme
    assert readme.count("**0.") == 2


@pytest.mark.unit
def test_a_run_scored_through_two_routes_lists_one_route_after_the_other():
    """Both under the run, sorted by the route's name and within it by step."""
    rows = [
        _entry("r", 2000, 0.4, route="mws"), _entry("r", 1000, 0.2, route="cc"),
        _entry("r", 2000, 0.3, route="cc"), _entry("r", 1000, 0.5, route="mws"),
        _entry("other", None, 0.45),
    ]
    table = build("t", rows, None, None)
    content = read_markdown(leaderboard.markdown(table))
    assert content == read_page(page.section(table))["t"]

    first, second = content["groups"][0]["blocks"]
    at = content["groups"][0]["headers"].index("postprocess") - len(RUN_HEADERS)
    assert [(row[0], row[at]) for row in first["rows"]] == [
        ("1k", "cc"), ("2k", "cc"), ("1k", "mws"), ("2k", "mws")]
    assert first["best"] == 2 and first["run"] == ["1", "r", "—"]
    assert second["run"] == ["2", "other", "—"] and _steps(second) == ["—"]


@pytest.mark.unit
def test_no_header_says_which_way_is_better_the_pages_glossary_does():
    """The ranking column is the first metric column, under the metric's name alone, whichever way
    is better; with a metric where lower is better the lowest value ranks first and is the marked
    entry. The arrows are the glossary's, under the table on the page."""
    def ranked(higher: bool) -> dict[str, Any]:
        rows = [_entry("a", 1000, 0.5), _entry("a", 2000, 0.2), _entry("b", 1000, 0.3)]
        for row in rows:
            row.ranking["higher_is_better"] = higher
        table = build("t", rows, None, None)
        content = read_markdown(leaderboard.markdown(table))
        assert content == read_page(page.section(table))["t"]
        return content["groups"][0]

    up, down = ranked(True), ranked(False)
    assert up["headers"][5:] == down["headers"][5:] == ["postprocess", "voxel_instance.pq"]
    assert [(b["run"][1], b["best"]) for b in up["blocks"]] == [("a", 0), ("b", None)]
    assert [(b["run"][1], b["best"]) for b in down["blocks"]] == [("a", 1), ("b", None)]
    table = build("t", [_entry("a", 1000, 0.5)], None, None)
    html, readme = page.section(table), leaderboard.markdown(table)
    assert '<th class="n"><span class="pre">voxel_instance.</span>pq</th>' in html
    assert '<dt><span class="arrow">↑</span> pq</dt>' in html
    assert "is better" not in html + readme and "↑" not in readme


LINEAGE = [
    {"kind": "run", "experiment": "lmd_ssl_v3_cellmap", "config": "1a_base_250k",
     "run": "lmd3cm__1a_base_250k_20261201_100754", "algorithm": "semantic_seg",
     "decoder": "unetr", "model": "dinov3_vit3d", "patch_size": 8, "window": 256,
     "steps": 25000, "seed": 0},
    {"kind": "run", "experiment": "lmd_ssl_v3", "config": "1a_base",
     "run": "lmd3__1a_base_20261125_011836", "step": 250000, "algorithm": "simmim",
     "model": "dinov3_vit3d", "patch_size": 8, "window": 256, "steps": 250000, "seed": 0},
    {"kind": "checkpoint", "path": "/models/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth"},
]


@pytest.mark.unit
def test_model_pretraining_and_stages_read_the_same_in_both():
    """A run with recorded stages, and a producer that declares its own start: the cells and the
    lines of each run's panel, as the README lists them and as the page folds them away."""
    run = "lmd3cm__1a_base_250k_20261201_100754"
    rows = [
        _entry(run, 10000, 0.52, lineage=LINEAGE), _entry(run, 5000, 0.40, lineage=LINEAGE),
        _entry("cellpose-sam_ft", 0, 0.6, attrs={"pretraining": "Cellpose-SAM | cpsam",
                                                 "description": "fine-tuned on\nframes 1 and 25"}),
        _entry("ffn", None, 0.3),
    ]
    table = build("t", rows, None, None)
    content = read_markdown(leaderboard.markdown(table))
    assert content == read_page(page.section(table))["t"]

    outside, ours, bare = content["groups"][0]["blocks"]
    assert outside["run"] == ["1", "cellpose-sam_ft", "Cellpose-SAM | cpsam"]
    assert outside["details"] == ["description: fine-tuned on frames 1 and 25"]
    assert ours["run"] == ["2", "1a_base_250k", "lmd_ssl_v3 / 1a_base / step 250k"]
    assert ours["details"] == [
        "finetuning: lmd_ssl_v3_cellmap / 1a_base_250k · semantic_seg, unetr decoder"
        " · dinov3_vit3d, patch 8, window 256 · 25k steps · seed 0 · started 2026-12-01",
        "pretraining: lmd_ssl_v3 / 1a_base / step 250k of 250k · simmim"
        " · dinov3_vit3d, patch 8, window 256 · seed 0 · started 2026-11-25",
        "base model: dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
    ]
    # The page sets a line's label apart and colors its name as it colors a pretraining cell.
    assert ('<li><span class="lab">pretraining:</span><span class="sep"> </span>'
            '<span class="exp">lmd_ssl_v3</span><span class="sep"> / </span>'
            '<span class="cfg">1a_base</span><span class="sep"> / </span>'
            '<span class="stp">step 250k of 250k</span><span class="sep"> · </span>'
            '<span class="fac">simmim · dinov3_vit3d, patch 8, window 256 · seed 0</span>'
            '<span class="sep"> · </span><span class="fac">started 2026-11-25</span></li>'
            ) in page.section(table)
    assert bare["run"] == ["3", "ffn", "—"] and bare["details"] == []
    # The page sets the pieces of a pretraining cell apart: experiment, config and step.
    assert ('<td><span class="run"><span class="exp">lmd_ssl_v3</span><span class="sep"> / </span>'
            '<span class="cfg">1a_base</span><span class="sep"> / </span>'
            '<span class="stp">step 250k</span></span></td>') in page.section(table)
    assert '<span class="run"><span class="cfg">Cellpose-SAM | cpsam</span></span>' in \
        page.section(table)
    assert '<span class="run"><span class="non">—</span></span>' in page.section(table)
    # A cell's own `|` cannot end the README's cell.
    assert "| Cellpose-SAM \\| cpsam |" in leaderboard.markdown(table)


@pytest.mark.unit
def test_the_page_folds_a_runs_entries_and_stages_behind_its_name():
    """A run's name is a button when there is something behind it: the entries of a run of
    several, the stages of a run that records any. A lone entry without stages is plain text."""
    rows = [
        _entry("several", 1000, 0.5), _entry("several", 2000, 0.7),
        _entry("staged", 1000, 0.6, lineage=LINEAGE),
        _entry("plain", 1000, 0.4),
    ]
    html = page.section(build("t", rows, None, None))
    several, staged, plain = html.split('<tbody class="block">')[1:]
    assert 'aria-expanded="false"><span class="run">several</span></button>' in several
    assert '<span class="count">2 entries</span>' in several
    assert several.count('<tr class="entry') == 2 and several.count('<tr class="entry top"') == 1
    assert '<tr class="more">' not in several
    assert "<button" in staged and "count" not in staged and '<tr class="entry' not in staged
    assert staged.count("<li>") == 3
    assert "<button" not in plain and '<tr class="more">' not in plain
    # An entry's row leaves the run's cells empty; the run's own line holds them.
    assert '<tr class="entry" data-id="several.step1000.mws"><td></td><td></td><td></td>' in several
    assert ('<tr class="entry top" data-id="several.step2000.mws"><td></td><td></td>'
            '<td class="mark"></td>') in several


@pytest.mark.unit
def test_a_long_region_list_is_set_in_columns_and_still_reads_the_same():
    """Up to `page.REGION_ROWS` volumes the page lists one per row; above that it sets the list in
    columns. The README names the same volumes either way."""
    def table(count: int) -> TaskTable:
        volumes = {f"v{i:02d}": {"origin": [0, 0, 0], "shape": [4, 4, 4], "whole_region": True}
                   for i in range(count)}
        return build("t", [replace(_row("a", 0.5), region={"volumes": volumes})], None, None)

    at, above = table(page.REGION_ROWS), table(page.REGION_ROWS + 1)
    assert "<ul>" in page.section(at) and '<ul class="cols">' not in page.section(at)
    assert '<ul class="cols">' in page.section(above) and "<ul>" not in page.section(above)
    for each, count in ((at, page.REGION_ROWS), (above, page.REGION_ROWS + 1)):
        content = read_markdown(leaderboard.markdown(each))
        assert content == read_page(page.section(each))["t"]
        assert len(content["groups"][0]["region"].split("; ")) == count


@pytest.mark.unit
def test_the_crops_sit_in_a_box_of_their_own_under_the_glossary_folded_away():
    """Each table is followed by its glossary, then by a box holding its test crops: a `<details>`
    that stays closed until its label, which gives their number, is clicked."""
    table = build("t", [_row("a", 0.5), _row("c", 0.6, shape=8)], None, None)   # two regions
    html = page.section(table)
    sets = html.split('<div class="set">')[1:]
    assert len(table.groups) == len(sets) == 2
    for part in sets:
        order = [part.index(mark) for mark in (
            "<table>", '<dl class="legend card">', '<div class="crops card">',
            '<details class="region"><summary>Test crops (1):</summary><ul>')]
        assert order == sorted(order)
        # Closed: the tag carries no `open`. One list only: no record holds a fit split.
        assert part.count("<details") == part.count('<details class="region">') == 1


@pytest.mark.unit
def test_the_fit_crops_are_listed_under_the_test_crops_where_a_record_holds_them():
    """The fit split is the one the best-ranked record that states any holds: a record scored
    through a config without `[data.fit]` holds none. Its list is folded away like the test
    crops', set in columns when long, and is the page's alone."""
    def fitted(run: str, value: float, names: list[str] | None) -> Submission:
        row = _entry(run, 1000, value)
        row.config["fit_volumes"] = names and [{"name": name, "path": "/x"} for name in names]
        return row

    table = build("t", [fitted("a", 0.9, None), fitted("b", 0.5, ["f1", "f2"])], None, None)
    assert table.groups[0].fit == ("f1", "f2")
    html, readme = page.section(table), leaderboard.markdown(table)
    assert ('</ul></details><details class="fit"><summary>Fit crops (2):</summary>'
            "<ul><li>f1</li><li>f2</li></ul></details></div>") in html
    assert html.count("<details") == 2 and html.count('<details class="region">') == 1
    assert FIT_LABEL not in readme and read_markdown(readme) == read_page(html)["t"]

    many = [f"f{i:02d}" for i in range(page.REGION_ROWS + 1)]
    assert f'<details class="fit"><summary>Fit crops ({len(many)}):</summary><ul class="cols">' in \
        page.section(build("t", [fitted("a", 0.9, many)], None, None))
    assert '<details class="fit">' not in \
        page.section(build("t", [fitted("a", 0.9, None)], None, None))


@pytest.mark.unit
def test_an_empty_task_reads_the_same_in_both():
    table = build("t", [], "https://example.org/t.html", None)
    content = read_markdown(leaderboard.markdown(table))
    assert content == read_page(page.section(table))["t"]
    assert content["note"] and content["empty"] and content["views"] is None


@pytest.mark.unit
def test_every_metric_declares_the_direction_and_meaning_of_its_table_keys():
    """The page's arrows, highlight and glossary come from `key_info`, so every key a metric can
    put in a table needs one, and its ranking key must agree with `higher_is_better`."""
    import components  # noqa: F401  (populates the registry)
    from metrics.registry import MetricRegistry

    for name in MetricRegistry.available():
        metric = MetricRegistry.get(name)
        keys = (metric.primary, *metric.report_keys)
        assert not [k for k in keys if k not in metric.key_info], name
        assert metric.key_info[metric.primary].higher_is_better is metric.higher_is_better, name
        assert all(info.description for info in metric.key_info.values()), name

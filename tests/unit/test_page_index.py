"""The page's list of benchmarks: every task once, under what it ranks on, with a link to each of
its versions; the archived tasks after the others, in a fold that starts closed; a header of
fixed size.

The list is the page when no task is open and the menu above an open one, so it is the only way
from one task to another: a version missing from it cannot be reached, and a header that held
something per task would grow with every task added.
"""
from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest

from report import page
from report.record import Submission, load_task, task_names, task_version
from report.table import build

ROOT = Path(__file__).resolve().parents[2] / "leaderboard"


class IndexReader(HTMLParser):
    """The groups of the page's `<nav>`: each one's title, what it ranks by, and its rows.

    A row is a task: its name, where the name leads, and its `versions` (where each leads, and
    its label). A name without a version has no `versions`. The groups inside the fold of
    archived tasks are read into `archive`, with the fold's title, its note and whether it
    starts open.
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.groups: list[dict[str, Any]] = []
        self.archive: dict[str, Any] | None = None
        self.into = self.groups            # the groups being read: the list's, or the fold's
        self.inside = False
        self.path: list[str] = []          # open tags inside the nav, innermost last
        self.version: dict[str, str] | None = None      # the version link being read

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        if tag == "nav":
            self.inside = True
        elif self.inside and tag != "wbr":      # a line-break hint inside a name: no end tag
            self.path.append(tag)
            if tag == "details":
                self.archive = {"title": "", "note": "", "open": "open" in a, "groups": []}
                self.into = self.archive["groups"]
            elif tag == "h2":
                self.into.append({"title": "", "ranked": "", "tasks": []})
            elif tag == "li":
                self.into[-1]["tasks"].append({"href": "", "name": ""})
            elif tag == "a" and "ver" in (a.get("class") or "").split():
                self.version = {"href": str(a["href"]), "label": ""}
                self.into[-1]["tasks"][-1].setdefault("versions", []).append(self.version)
            elif tag == "a":
                self.into[-1]["tasks"][-1]["href"] = a["href"]

    def handle_data(self, data: str) -> None:
        if not self.inside or not self.path:
            return
        if self.version is not None:
            self.version["label"] += data
        elif "a" in self.path and self.path[-1] == "b":
            self.into[-1]["tasks"][-1]["name"] += data
        elif "h2" in self.path:
            self.into[-1]["ranked" if self.path[-1] == "small" else "title"] += data
        elif "summary" in self.path and self.archive is not None:
            self.archive["note" if self.path[-1] == "small" else "title"] += data

    def handle_endtag(self, tag: str) -> None:
        if tag == "nav":
            self.inside = False
        elif self.inside:
            self.path.pop()
            if tag == "a":
                self.version = None
            elif tag == "details":
                self.into = self.groups


def _read(html: str) -> IndexReader:
    reader = IndexReader()
    reader.feed(html)
    reader.close()
    return reader


def read_index(html: str) -> list[dict[str, Any]]:
    """The groups of the current tasks."""
    return _read(html).groups


def read_archive(html: str) -> dict[str, Any] | None:
    """The fold of archived tasks: its title, its note, whether it starts open and its groups.
    None for a list without one."""
    return _read(html).archive


def _header(html: str) -> str:
    return html[html.index("<header>"):html.index("</header>")]


def _title_links(section: str) -> tuple[list[str], list[str]]:
    """The version links by a section's title: where each leads, and which are marked as open."""
    head = section[:section.index('<p class="note">')]
    return (re.findall(r'href="#([^"]+)"', head),
            re.findall(r'class="ver on" href="#([^"]+)"', head))


def _title(section: str) -> str:
    """A section's title as shown."""
    return re.findall(r'<h2 class="mono">([^<]*)</h2>', section)[0]


def _row(metric: str, key: str) -> Submission:
    return Submission(
        task_name="t", producer={"step": 5}, scores={metric: {key: 0.5}},
        ranking={"metric": metric, "key": key, "value": 0.5, "higher_is_better": True},
        postprocess={"describe": "identity"},
        region={"volumes": {"v": {"origin": [0, 0, 0], "shape": [4, 4, 4], "whole_region": True}}},
        config={}, label="a",
    )


@pytest.mark.unit
def test_every_version_is_listed_once_in_its_tasks_row_under_what_it_ranks_on():
    names = task_names(ROOT)
    html = page.render_page(ROOT)
    groups = read_index(html) + (read_archive(html) or {"groups": []})["groups"]
    listed = [v["href"] for g in groups for task in g["tasks"] for v in task["versions"]]
    assert names and sorted(listed) == sorted(f"#{name}" for name in names)
    for group in groups:
        for task in group["tasks"]:
            numbers = [int(version["label"][1:]) for version in task["versions"]]
            assert numbers == sorted(numbers, reverse=True), task["name"]      # newest first
            assert task["href"] == task["versions"][0]["href"], task["name"]   # the name opens it
            for version in task["versions"]:
                name = version["href"][1:]
                assert name == f"{task['name']}_{version['label']}"
                ranking = load_task(ROOT, name)[0].ranking
                assert group["title"] == page.KINDS.get(ranking["metric"], ranking["metric"]), name
                assert group["ranked"] == f"ranked by {ranking['key']}", name


@pytest.mark.unit
def test_every_title_is_the_tasks_name_then_a_link_to_each_version_the_open_one_marked():
    by_task: dict[str, list[str]] = {}
    for name in task_names(ROOT):
        by_task.setdefault(task_version(name)[0], []).append(name)
    assert any(len(names) > 1 for names in by_task.values()), "no task has two versions"
    html = page.render_page(ROOT)
    for task, names in by_task.items():
        newest_first = sorted(names, key=lambda name: task_version(name)[1] or 0,
                              reverse=True)
        for name in names:
            section = html[html.index(f'<section id="{name}">'):]
            assert _title(section) == task, name          # the marked link says which version
            assert _title_links(section) == (newest_first, [name]), name

    # A task with one version shows that one, marked. A name without a version shows none, and
    # a section given no versions keeps the version in its title.
    one = build("cells_v1", [_row("voxel_instance", "pq")], None, None)
    plain = build("cells", [_row("voxel_instance", "pq")], None, None)
    assert _title_links(page.section(one, [one])) == (["cells_v1"], ["cells_v1"])
    assert _title(page.section(one, [one])) == "cells" and _title(page.section(one)) == "cells_v1"
    assert _title(page.section(plain, [plain])) == "cells"
    assert 'class="ver' not in page.section(one) + page.section(plain, [plain])


@pytest.mark.unit
def test_a_task_has_one_row_with_a_link_to_each_version_newest_first():
    tables = [
        build("cells_v1", [_row("voxel_instance", "pq"), _row("voxel_instance", "pq")], None, None),
        build("cells_v2", [_row("voxel_instance", "pq")], None, None),
        build("cells_crop_v2", [_row("voxel_instance", "pq")], None, None),
        build("cells", [_row("voxel_instance", "pq")], None, None),      # a name without a version
    ]
    assert read_index(f"<nav>{page.index(tables)}</nav>") == [
        {"title": "Instance segmentation", "ranked": "ranked by pq", "tasks": [
            {"href": "#cells_v2", "name": "cells", "versions": [
                {"href": "#cells_v2", "label": "v2"}, {"href": "#cells_v1", "label": "v1"}]},
            {"href": "#cells_crop_v2", "name": "cells_crop", "versions": [
                {"href": "#cells_crop_v2", "label": "v2"}]},
            {"href": "#cells", "name": "cells"}]},
    ]
    assert task_version("cells_v12") == ("cells", 12)
    assert [task_version(name)[1] for name in ("cells", "cells_v0", "cells_v01")] == [None] * 3


@pytest.mark.unit
def test_groups_are_the_kinds_then_other_metrics_then_tasks_without_records():
    tables = [
        build("empty", [], None, None),
        build("new", [_row("some_new_metric", "score")], None, None),
        build("classes", [_row("semantic", "mean_iou")], None, None),
        build("cells_b", [_row("voxel_instance", "pq")], None, None),
        build("cells_a", [_row("voxel_instance", "pq"), _row("voxel_instance", "pq")], None, None),
    ]
    assert read_index(f"<nav>{page.index(tables)}</nav>") == [
        {"title": "Instance segmentation", "ranked": "ranked by pq", "tasks": [
            {"href": "#cells_b", "name": "cells_b"}, {"href": "#cells_a", "name": "cells_a"}]},
        {"title": "Semantic segmentation", "ranked": "ranked by mean_iou", "tasks": [
            {"href": "#classes", "name": "classes"}]},
        {"title": "some_new_metric", "ranked": "ranked by score", "tasks": [
            {"href": "#new", "name": "new"}]},
        {"title": "No records yet", "ranked": "", "tasks": [
            {"href": "#empty", "name": "empty"}]},
    ]


@pytest.mark.unit
def test_archived_tasks_come_after_the_others_in_a_fold_that_starts_closed():
    tables = [
        build("cells_v1", [_row("voxel_instance", "pq")], None, None),
        build("cells_v2", [_row("voxel_instance", "pq")], None, None),
        build("old_cells_v1", [_row("voxel_instance", "pq")], None, None),
        build("old_cells_v2", [_row("voxel_instance", "pq")], None, None),
        build("old_classes_v1", [_row("semantic", "mean_iou")], None, None),
    ]
    html = f"<nav>{page.index(tables, archived=('old_cells', 'old_classes'))}</nav>"
    assert read_index(html) == [
        {"title": "Instance segmentation", "ranked": "ranked by pq", "tasks": [
            {"href": "#cells_v2", "name": "cells", "versions": [
                {"href": "#cells_v2", "label": "v2"}, {"href": "#cells_v1", "label": "v1"}]}]},
    ]
    # The fold holds every version of an archived task, in cards like the ones above it.
    assert read_archive(html) == {
        "title": page.ARCHIVED_TITLE, "note": page.ARCHIVED_NOTE, "open": False, "groups": [
            {"title": "Instance segmentation", "ranked": "ranked by pq", "tasks": [
                {"href": "#old_cells_v2", "name": "old_cells", "versions": [
                    {"href": "#old_cells_v2", "label": "v2"},
                    {"href": "#old_cells_v1", "label": "v1"}]}]},
            {"title": "Semantic segmentation", "ranked": "ranked by mean_iou", "tasks": [
                {"href": "#old_classes_v1", "name": "old_classes", "versions": [
                    {"href": "#old_classes_v1", "label": "v1"}]}]},
        ]}
    assert html.index("#cells_v2") < html.index("<details") < html.index("#old_cells_v2")

    # No archived task, no fold. A task is archived by its name without the version.
    everything = read_index(f"<nav>{page.index(tables, archived=())}</nav>")
    assert [task["name"] for group in everything for task in group["tasks"]] == \
        ["cells", "old_cells", "old_classes"]
    assert read_archive(f"<nav>{page.index(tables, archived=())}</nav>") is None
    assert read_archive(f"<nav>{page.index(tables, archived=('old_cells_v1',))}</nav>") is None


@pytest.mark.unit
def test_the_fold_holds_the_tasks_that_the_page_names_as_archived_and_the_list_the_others():
    tasks = {task_version(name)[0] for name in task_names(ROOT)}
    unknown = set(page.ARCHIVED) - tasks
    assert not unknown, f"page.ARCHIVED names tasks without a leaderboard: {sorted(unknown)}"
    html = page.render_page(ROOT)
    archive = read_archive(html)
    folded = [task["name"] for group in archive["groups"] for task in group["tasks"]] \
        if archive else []
    listed = [task["name"] for group in read_index(html) for task in group["tasks"]]
    assert sorted(folded) == sorted(page.ARCHIVED)
    assert sorted(listed) == sorted(tasks - set(page.ARCHIVED))
    assert archive is None or not archive["open"]


@pytest.mark.unit
def test_the_header_is_the_same_for_any_number_of_tasks(tmp_path):
    assert task_names(ROOT) and not task_names(tmp_path)
    full, empty = page.render_page(ROOT), page.render_page(tmp_path)
    assert _header(full) == _header(empty)
    assert not read_index(empty) and "<section" not in empty

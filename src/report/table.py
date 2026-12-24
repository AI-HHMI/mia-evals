"""What one task's leaderboard shows, decided once for both of its renderings.

`leaderboard.render_task` writes it as the task's README.md and `page.section` as the task's part
of leaderboard/index.html. Both format a `TaskTable` from `build` and neither reads records itself,
so the two cannot drift apart: the same rows in the same order, the same columns under the same
headers, the same cell text, the same links and the same preamble. The page adds presentation only
-- sortable columns, each column's best value highlighted, the list of benchmarks, a glossary of
the metric keys -- and takes that from here as well; the directions and descriptions are the
metrics' own (`BaseMetric.key_info`). tests/unit/test_leaderboard_sync.py reads both outputs back
and holds them to the same content.

**A table lists runs.** A record is one checkpoint of one run through one scoring route, and a run
may have many. Its entries stay together as a `Block`, by route and then by step, and the block
takes the rank of its best entry. The record's name is not shown: `model`, `pretraining` and `step`
say what it packs into one string, and `report.lineage` says where the first two come from.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .common import cell, key_info, region_key, report_keys, truth_kind
from .lineage import (
    details,
    model_label,
    pretraining,
    pretraining_parts,
    run_key,
    short_count,
)
from .links import Link, artifact_directory, checkpoint_directory, known_missing, link_entries
from .record import Submission

#: Preamble text, shown word for word by both renderings.
LINKS_NOTE = ("The artifact/checkpoint/view links below point to locations on the Janelia cluster "
              "and will only work on the Janelia network.")
VIEWS_TEXT = "neuroglancer views for every row below"
MIXED_REGIONS = ("Scored over different regions, so the groups below are **not** comparable with "
                 "one another. Several of these metrics change with extent.")
REGION_LABEL = "Test crops:"
FIT_LABEL = "Fit crops:"
NO_RECORDS = "No records yet."
RUNS_LABEL = "Runs:"

#: Secondary metric columns per table, beyond the ranking one. A metric names its own, in order
#: (`report_keys`); whatever falls past this stays in the record.
MAX_EXTRA_COLUMNS = 6

#: The columns that describe a run, not one of its entries: both renderings show them once per run.
RUN_KINDS = ("rank", "model", "pretraining")


@dataclass(frozen=True)
class Column:
    """One column. `kind` is "rank", "model", "pretraining", "step", "links", "metric",
    "postprocess" or "truth"."""

    kind: str
    header: str
    #: For a metric column: the metric and its key, which direction is better (None when the
    #: metric does not say) and the metric's description of the key.
    metric: str = ""
    key: str = ""
    higher_is_better: bool | None = None
    description: str = ""


@dataclass(frozen=True)
class Cell:
    """One cell's text. A rank, step or metric cell also carries the number it sorts on, a metric
    cell whether it is its column's best; a links cell carries its entries, its text being their
    labels; a pretraining cell carries its text in `(role, text)` pieces as well
    (`lineage.pretraining_parts`)."""

    text: str
    value: float | None = None
    best: bool = False
    links: tuple[Link, ...] = ()
    parts: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Row:
    identifier: str
    cells: tuple[Cell, ...]


@dataclass(frozen=True)
class Block:
    """One run: its entries by scoring route, then by step. `best` indexes the entry that ranks the
    run, `details` are the lines of its panel. The `RUN_KINDS` cells are the same in every row."""

    rows: tuple[Row, ...]
    best: int
    details: tuple[tuple[tuple[str, str], ...], ...]


@dataclass(frozen=True)
class Group:
    """The runs scored over one region, in ranking order, under their columns. `fit` names the
    volumes of the task's fit split, as the records hold it; the page lists them."""

    region: str
    columns: tuple[Column, ...]
    blocks: tuple[Block, ...]
    fit: tuple[str, ...] = ()

    @property
    def rows(self) -> tuple[Row, ...]:
        """Every entry, block by block."""
        return tuple(row for block in self.blocks for row in block.rows)


@dataclass(frozen=True)
class TaskTable:
    name: str
    #: The task's views page, or None when it has none.
    views: str | None
    ranking_key: str
    entries: int
    groups: tuple[Group, ...]

    @property
    def mixed_regions(self) -> bool:
        return len(self.groups) > 1


def build(task_name: str, submissions: list[Submission], views: str | None,
          shares: dict[str, str] | None,
          missing: Callable[[Path], bool] = known_missing) -> TaskTable:
    """Everything a task's leaderboard shows, from its records: a group per region scored over."""
    show_truth = len({truth_kind(s) for s in submissions}) > 1
    by_region: dict[str, list[Submission]] = {}
    for submission in submissions:
        by_region.setdefault(region_key(submission), []).append(submission)
    groups = tuple(_group(region, by_region[region], show_truth, shares, missing)
                   for region in sorted(by_region))
    ranking_key = str(submissions[0].ranking.get("key", "?")) if submissions else "—"
    return TaskTable(task_name, views, ranking_key, len(submissions), groups)


def _number(value: Any) -> float | None:
    """What a cell sorts on, or None for a value that is not a plain number."""
    is_number = isinstance(value, int | float) and not isinstance(value, bool)
    return float(value) if is_number else None


def _group(region: str, group: list[Submission], show_truth: bool,
           shares: dict[str, str] | None, missing: Callable[[Path], bool]) -> Group:
    ranking = group[0].ranking
    metric, key = str(ranking.get("metric", "?")), str(ranking.get("key", "?"))
    higher = bool(ranking.get("higher_is_better", True))
    group = sorted(group, key=lambda s: s.ranking.get("value", 0.0), reverse=higher)

    # Columns in the order the *metrics* declare, not discovery order. A union over sorted keys
    # gave the alphabetically-first six, which for an instance task meant a constant setting and
    # a misleading count while the diagnostic split/merge terms were dropped. `report_keys` lives
    # on the metric because it knows which of its outputs are diagnostic; anything a metric does
    # not name stays out of the table and remains in the record.
    extra: list[tuple[str, str]] = []
    for submission in group:
        for name in sorted(submission.scores):
            for inner in report_keys(name):
                if ((name, inner) != (metric, key) and (name, inner) not in extra
                        and inner in submission.scores[name]):
                    extra.append((name, inner))
    extra = extra[:MAX_EXTRA_COLUMNS]

    ranked = key_info(metric).get(key)
    # The ranking metric is the first metric column. Which way it is better is the page glossary's
    # to say, as for every other key.
    metric_columns = [Column("metric", f"{metric}.{key}", metric, key, higher,
                             ranked.description if ranked else "")]
    for name, inner in extra:
        info = key_info(name).get(inner)
        metric_columns.append(Column("metric", f"{name}.{inner}", name, inner,
                                     info.higher_is_better if info else None,
                                     info.description if info else ""))
    # How a row was scored (post-processor, truth route) comes before the numbers it produced.
    columns = (Column("rank", "#"), Column("model", "model"),
               Column("pretraining", "pretraining"), Column("step", "step"),
               Column("links", "links"), Column("postprocess", "postprocess"),
               *([Column("truth", "truth")] if show_truth else []), *metric_columns)

    def numbers(submission: Submission) -> list[Any]:
        return [submission.ranking.get("value"),
                *(submission.scores.get(n, {}).get(i) for n, i in extra)]

    best: list[float | None] = []
    for j, column in enumerate(metric_columns):
        found = [n for n in (_number(numbers(s)[j]) for s in group) if n is not None]
        if not found or column.higher_is_better is None:
            best.append(None)
        else:
            best.append(max(found) if column.higher_is_better else min(found))

    def entry(submission: Submission, run: tuple[Cell, ...]) -> Row:
        links = tuple(link_entries(
            [("artifacts", artifact_directory(submission.producer)),
             ("checkpoint", checkpoint_directory(submission.producer, submission.provenance))],
            shares, missing,
        ))
        scores = []
        for value, top in zip(numbers(submission), best, strict=True):
            number = _number(value)
            scores.append(Cell(cell(value), number, number is not None and number == top))
        step = submission.producer.get("step")
        cells = (
            *run,
            Cell(short_count(step), _number(step)),
            Cell(" · ".join(link.label for link in links) or "—", links=links),
            Cell(str(submission.postprocess.get("describe", "—"))),
            *([Cell(truth_kind(submission))] if show_truth else []),
            *scores,
        )
        return Row(submission.identifier(), cells)

    # A run's entries by scoring route, a route's in step order; the runs by their best entry.
    # `group` is in ranking order, so a run's first entry there is its best one.
    runs: dict[str, list[Submission]] = {}
    for submission in group:
        runs.setdefault(run_key(submission), []).append(submission)
    blocks = []
    for position, by_rank in enumerate(runs.values(), start=1):
        top = by_rank[0]
        entries = sorted(by_rank, key=_order_in_run)
        run = (Cell(str(position), float(position)), Cell(model_label(top)),
               Cell(pretraining(top), parts=pretraining_parts(top)))
        blocks.append(Block(tuple(entry(s, run) for s in entries),
                            next(i for i, s in enumerate(entries) if s is top), details(top)))
    # The fit split as the best-ranked entry that records one states it; a record scored through
    # a config without `[data.fit]`, or before the split was recorded, holds none.
    fit = next((tuple(str(volume.get("name")) for volume in volumes)
                for s in group if (volumes := s.config.get("fit_volumes"))), ())
    return Group(region, columns, tuple(blocks), fit)


def _order_in_run(submission: Submission) -> tuple[str, bool, float, str]:
    """Where an entry sits within its run: by the name of its scoring route, then by step."""
    step = _number(submission.producer.get("step"))
    return (submission.route or str(submission.postprocess.get("name") or ""),
            step is not None, step or 0.0, submission.identifier())

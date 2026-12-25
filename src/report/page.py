"""One self-contained, sortable HTML page of every task's leaderboard: `leaderboard/index.html`.

Each task's section shows exactly what the task's README.md shows -- both are `table.build`'s
content, written once as markdown (`leaderboard.markdown`) and once here -- with presentation on
top: sortable columns, each column's best value highlighted in the metric's own direction, a
glossary of the metric keys, and under it the test crops and the fit crops, each a list folded
away until its label is clicked. A run is one line, its best entry; its name unfolds the run's
entries, by scoring route and then by step, and its stages.

One task is shown at a time, the one the URL's `#task` names. Without one the page shows the list of
benchmarks (`index`), and above a task that same list is the menu its header's one button opens,
so the header is one row however many tasks there are. The list gives a task one row with a link
to each of its versions (`<task>_v<N>`), and a task's section shows those links by its title.
The tasks named in `ARCHIVED` sit under the others, in a fold that starts closed.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from html import escape
from pathlib import Path

from .common import views_link
from .links import Link, default_shares
from .record import load_task, task_names, task_version
from .table import (
    FIT_LABEL,
    LINKS_NOTE,
    MIXED_REGIONS,
    NO_RECORDS,
    REGION_LABEL,
    RUN_KINDS,
    VIEWS_TEXT,
    Block,
    Cell,
    Column,
    Group,
    TaskTable,
    build,
)

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport"
 content="width=device-width, initial-scale=1">
<!-- GENERATED FILE -- do not edit by hand. Regenerate with `mia-evals leaderboard`. -->
<title>mia-evals leaderboard</title>
<style>
 :root { --bg: #f6f7f9; --card: #fff; --ink: #14181f; --muted: #5d6675; --line: #e3e6eb;
  --head: #f1f3f6; --sub: #f8f9fb; --hover: #f5f8ff; --accent: #2557d6; --accent-soft: #e8eefc;
  --best: #0a7d4f; --best-soft: #e3f4ec; --exp: #8a3ea8; --stp: #b45309;
  --shadow: 0 1px 2px rgba(16,24,40,.06), 0 1px 3px rgba(16,24,40,.08);
  --pop: 0 12px 32px rgba(16,24,40,.18); }
 @media (prefers-color-scheme: dark) { :root { --bg: #0e1116; --card: #161b22; --ink: #e6e9ee;
  --muted: #9aa4b2; --line: #262d38; --head: #1b212b; --sub: #12161c; --hover: #1a2230;
  --accent: #7aa2ff; --accent-soft: #1b2842; --best: #4cc38a; --best-soft: #143324;
  --exp: #d6a2ee; --stp: #e0a458; --shadow: none; --pop: 0 12px 32px rgba(0,0,0,.6); } }
 * { box-sizing: border-box; }
 body { margin: 0; background: var(--bg); color: var(--ink); font: 14px/1.5 -apple-system,
  BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif; -webkit-font-smoothing: antialiased; }
 a { color: var(--accent); text-decoration: none; } a:hover { text-decoration: underline; }
 .mono, .run, code, dl.legend dt, .group b, .ver { font-family: ui-monospace,
  SFMono-Regular, Menlo, Consolas, monospace; }
 header { background: var(--card); border-bottom: 1px solid var(--line); }
 .wrap { max-width: 1400px; margin: 0 auto; padding: 0 24px; }
 header .wrap { padding-top: 28px; padding-bottom: 24px; }
 .bar { display: flex; align-items: center; gap: 16px; }
 h1 { flex: 1; margin: 0; font-size: 26px; font-weight: 700; letter-spacing: -.02em; }
 h1 a { color: inherit; } h1 a:hover { text-decoration: none; }
 /* GitHub's mark, unmodified and in black or white, as its logo rules ask */
 .repo { display: flex; color: #000; } .repo svg { width: 20px; height: 20px; fill: currentColor; }
 @media (prefers-color-scheme: dark) { .repo { color: #fff; } }
 .lede { margin: 6px 0 0; color: var(--muted); max-width: 70ch; }
 #menu { display: none; align-items: center; gap: 6px; padding: 6px 12px; border: 1px solid
  var(--line); border-radius: 8px; background: var(--card); color: var(--ink); font: inherit;
  font-size: 13px; font-weight: 600; cursor: pointer; }
 #menu::after { content: "\\25BE"; color: var(--muted); }
 #menu:hover, #menu[aria-expanded="true"] { border-color: var(--accent); color: var(--accent); }
 nav { max-width: 1400px; margin: 0 auto; padding: 28px 24px 0; }
 .groups { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(340px, 100%), 1fr));
  gap: 16px; align-items: start; }
 .group { overflow: hidden; }
 .group h2 { display: flex; justify-content: space-between; align-items: baseline; gap: 12px;
  margin: 0; padding: 12px 14px; font-size: 14px; letter-spacing: 0; }
 .group small { color: var(--muted); font-size: 12px; font-weight: 400; white-space: nowrap; }
 .group ul { margin: 0; padding: 0; list-style: none; }
 .group li { display: flex; align-items: baseline; border-top: 1px solid var(--line); }
 .group li:hover { background: var(--hover); } .group li.on { background: var(--accent-soft); }
 .group li > a { flex: 1; display: flex; justify-content: space-between; align-items: baseline;
  gap: 12px; padding: 7px 14px; color: var(--ink); }
 .group a:hover { text-decoration: none; }
 .group b { font-size: 12.5px; font-weight: 500; overflow-wrap: anywhere; }
 .group li > a:hover b, .group li.on b { color: var(--accent); }
 /* a task's versions: one link each, the open one marked */
 .vers { display: flex; gap: 6px; white-space: nowrap; } .group .vers { padding-right: 14px; }
 .ver { padding: 1px 9px; border: 1px solid var(--line); border-radius: 999px;
  background: var(--card); color: var(--ink); font-size: 12px; }
 .ver:hover, .ver.on { border-color: var(--accent); color: var(--accent); text-decoration: none; }
 .ver.on { font-weight: 600; }
 /* under the current tasks: the archived ones, folded away until their title is clicked */
 .archived { margin-top: 28px; }
 .archived summary { width: fit-content; list-style: none; cursor: pointer; user-select: none; }
 .archived summary::-webkit-details-marker { display: none; }
 .archived summary b { font-size: 16px; font-weight: 650; letter-spacing: -.01em; }
 .archived summary b::before { content: "\\25B8"; display: inline-block; width: 18px;
  color: var(--muted); font-size: 15px; }
 .archived[open] summary b::before { content: "\\25BE"; }
 .archived summary:hover b { color: var(--accent); }
 .archived summary:focus-visible { outline: 2px solid var(--accent); outline-offset: 4px;
  border-radius: 4px; }
 .archived summary small { display: block; padding-left: 18px; color: var(--muted);
  font-size: 13px; }
 /* auto-fill: a card here is as wide as a current task's card, however few there are */
 .archived .groups { margin-top: 14px;
  grid-template-columns: repeat(auto-fill, minmax(min(340px, 100%), 1fr)); }
 /* a benchmark is open: the header is one row, and the list is the menu its button opens */
 .board header .wrap { padding-top: 12px; padding-bottom: 12px; }
 .board h1 { font-size: 17px; letter-spacing: -.01em; }
 .board h1 a:hover { color: var(--accent); }
 .board .lede { display: none; }
 .board #menu { display: inline-flex; }
 .board nav { display: none; position: absolute; left: 0; right: 0; z-index: 10; padding-top: 8px; }
 .board nav.open { display: block; }
 .board .panel { padding: 6px; max-height: calc(100vh - 80px); overflow: auto;
  background: var(--card); border: 1px solid var(--line); border-radius: 12px;
  box-shadow: var(--pop); }
 .board .groups { gap: 6px 16px; }
 .board .group { border: 0; box-shadow: none; background: none; }
 .board .archived { margin-top: 6px; padding: 12px 0 6px; border-top: 1px solid var(--line); }
 .board .archived summary { margin-left: 14px; }
 .board .archived .groups { margin-top: 6px; }
 main.wrap { padding-bottom: 56px; }
 section { padding-top: 32px; scroll-margin-top: 120px; }
 h2 { margin: 0 0 4px; font-size: 20px; font-weight: 650; letter-spacing: -.01em; }
 .head { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 14px; margin: 0 0 4px; }
 .head h2 { margin: 0; }
 .note, .empty { margin: 0 0 16px; color: var(--muted); }
 .views { margin: 0 0 20px; }
 .mixed { margin: 0 0 20px; padding: 10px 14px; border-left: 3px solid var(--line);
  color: var(--muted); }
 /* under a table and its glossary: the test crops and the fit crops, each list folded away */
 .crops { padding: 14px 20px; color: var(--muted); font-size: 13px; }
 .crops details + details { margin-top: 8px; }
 .crops summary { width: fit-content; cursor: pointer; user-select: none; }
 .crops summary:hover { color: var(--ink); }
 .crops ul { margin: 4px 0 6px; padding-left: 20px; color: var(--ink); }
 .crops ul.cols { columns: 300px; column-gap: 32px; } .crops ul.cols li { break-inside: avoid; }
 .set + .set { margin-top: 36px; }
 .card { background: var(--card); border: 1px solid var(--line); border-radius: 12px;
  box-shadow: var(--shadow); }
 .scroll { overflow: auto; max-height: 75vh; border-radius: 12px; }
 table { border-collapse: separate; border-spacing: 0; width: 100%; }
 th, td { padding: 10px 14px; text-align: left; white-space: nowrap; border-bottom: 1px solid
  var(--line); }
 th { position: sticky; top: 0; z-index: 1; background: var(--head); color: var(--muted);
  font-size: 12px;
  font-weight: 600; letter-spacing: .02em; cursor: pointer; user-select: none; }
 th:hover { color: var(--ink); }
 th .pre { display: block; font-weight: 400; }
 th.asc::after { content: " \\25B2"; font-size: 9px; } th.desc::after { content: " \\25BC";
  font-size: 9px; }
 tbody:last-child tr:last-child td, tbody:last-child:not(.open) tr.sum td { border-bottom: 0; }
 tbody tr:hover td { background: var(--hover); }
 /* a run: one line, its best entry; its name unfolds its entries and its stages */
 tr.entry, tr.more { display: none; } .open tr.entry, .open tr.more { display: table-row; }
 tr.entry td, tr.more td { background: var(--sub); }
 tr.entry td { padding-top: 6px; padding-bottom: 6px; }
 /* the best entry's mark sits in a cell the entries leave empty, so no column changes width */
 td.mark::after { content: "best"; float: right; padding: 1px 6px; border-radius: 6px;
  background: var(--best-soft); color: var(--best); font-size: 11px; font-weight: 600; }
 tr.more td { white-space: normal; color: var(--muted); font-size: 12.5px; }
 /* the stages stay in view, and wrap, when the table is wider than the window */
 tr.more ul { position: sticky; left: 42px; width: fit-content; max-width: calc(100vw - 120px);
  margin: 0 0 0 28px; padding: 0; list-style: none; }
 tr.more li + li { margin-top: 2px; }
 /* a stage's line: its label, then its name in the colors of a pretraining cell */
 .lab { display: inline-block; min-width: 88px; color: var(--ink); font-weight: 600; }
 tr.more .exp, tr.more .cfg, tr.more .stp { font-family: ui-monospace, SFMono-Regular, Menlo,
  Consolas, monospace; font-size: 12px; }
 tr.more .cfg { color: var(--ink); }
 button.fold { all: unset; cursor: pointer; }
 button.fold::before { content: "\\25B8"; display: inline-block; width: 14px;
  color: var(--muted); font-size: 11px; }
 .open button.fold::before { content: "\\25BE"; }
 button.fold:hover .run { color: var(--accent); }
 button.fold:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px;
  border-radius: 4px; }
 .count { margin-left: 10px; font-size: 12px; color: var(--muted); }
 /* a pretraining cell: the experiment, the config and the step each in a color of their own */
 .exp { color: var(--exp); } .stp { color: var(--stp); } .sep, .non { color: var(--muted); }
 td.n { text-align: right; font-variant-numeric: tabular-nums; }
 th.n { text-align: right; }
 td.best { color: var(--best); font-weight: 650; }
 .run { font-size: 12.5px; }
 .tag { display: inline-block; padding: 1px 8px; border-radius: 6px; background: var(--head);
  font-size: 12px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
 .chip { display: inline-block; margin-right: 4px; padding: 2px 9px; border: 1px solid var(--line);
  border-radius: 999px; font-size: 12px; color: var(--accent); }
 .chip:hover { background: var(--accent-soft); text-decoration: none; }
 .missing, .nolink { margin-right: 8px; font-size: 12px; color: var(--muted); }
 .legend-gap { height: 24px; }
 dl.legend { display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 14px
  32px;
  margin: 0; padding: 20px; }
 dl.legend dt { margin-bottom: 2px; font-size: 12.5px; font-weight: 600; overflow-wrap: anywhere; }
  dl.legend dd { margin: 0; color: var(--muted); }
 .arrow { color: var(--accent); }
 .foot { margin-top: 32px; color: var(--muted); font-size: 12.5px; }
 @media (max-width: 640px) { .wrap { padding: 0 14px; } h1 { font-size: 22px; }
  nav { padding-left: 14px; padding-right: 14px; } dl.legend { grid-template-columns: 1fr; } }
</style></head><body>
<header><div class="wrap">
 <div class="bar"><h1><a href="#">mia-evals leaderboard</a></h1>
 <a class="repo" href="https://github.com/AI-HHMI/mia-evals" title="GitHub repository"
  aria-label="GitHub repository"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="
  M6.766 11.328c-2.063-.25-3.516-1.734-3.516-3.656
  0-.781.281-1.625.75-2.188-.203-.515-.172-1.609.063-2.062.625-.078 1.468.25
  1.968.703.594-.187 1.219-.281 1.985-.281.765 0 1.39.094 1.953.265.484-.437 1.344-.765
  1.969-.687.218.422.25 1.515.046 2.047.5.593.766 1.39.766 2.203 0 1.922-1.453 3.375-3.547
  3.64.531.344.89 1.094.89 1.954v1.625c0 .468.391.734.86.547C13.781 14.359 16 11.53 16 8.03
  16 3.61 12.406 0 7.984 0 3.563 0 0 3.61 0 8.031a7.88 7.88 0 0 0 5.172
  7.422c.422.156.828-.125.828-.547v-1.25c-.219.094-.5.156-.75.156-1.031
  0-1.64-.562-2.078-1.609-.172-.422-.36-.672-.719-.719-.187-.015-.25-.093-.25-.187
  0-.188.313-.328.625-.328.453 0 .844.281 1.25.86.313.452.64.655 1.031.655s.641-.14
  1-.5c.266-.265.47-.5.657-.656"/></svg></a>
 <button id="menu" type="button" aria-expanded="false" aria-controls="benchmarks">All benchmarks
 </button></div>
 <p class="lede">Model predictions scored on volumetric segmentation benchmarks.</p>
</div></header>
<nav id="benchmarks" aria-label="Benchmarks"><div class="panel">
__NAV__
</div></nav>
<main class="wrap">
__BODY__
<p class="foot">Generated from the records under <span class="mono">leaderboard/</span> by
<span class="mono">mia-evals leaderboard</span>, from the same tables as each task's README.md.</p>
</main>
<script>
const sections = [...document.querySelectorAll("section")];
const nav = document.querySelector("nav"), menu = document.getElementById("menu");
const drop = on => { nav.classList.toggle("open", on); menu.setAttribute("aria-expanded", on); };
// the one benchmark the #hash names; with an unknown or empty hash, the list of benchmarks
function show() {
  const id = decodeURIComponent(location.hash.slice(1));
  const board = sections.some(s => s.id === id);
  for (const s of sections) s.hidden = s.id !== id;
  for (const a of nav.querySelectorAll("a"))
   a.classList.toggle("on", board && a.hash.slice(1) === id);
  for (const li of nav.querySelectorAll("li")) li.classList.toggle("on", !!li.querySelector(".on"));
  document.body.classList.toggle("board", board);
  drop(false);
}
addEventListener("hashchange", show); show();
menu.onclick = () => drop(!nav.classList.contains("open"));
nav.onclick = e => { if (e.target.closest("a")) { drop(false); scrollTo(0, 0); } };
addEventListener("click", e => { if (!e.target.closest(".panel, #menu")) drop(false); });
addEventListener("keydown", e => {
  if (e.key === "Escape" && nav.classList.contains("open")) { drop(false); menu.focus(); }
});
for (const th of document.querySelectorAll("th")) th.title = "Click to sort";
for (const th of document.querySelectorAll("th")) th.onclick = () => {
  const table = th.closest("table"), col = th.cellIndex;
  const dir = th.classList.contains("desc") ? 1 : -1;      // first click is descending
  for (const h of table.querySelectorAll("th")) h.classList.remove("asc", "desc");
  th.classList.add(dir > 0 ? "asc" : "desc");
  // a run is a <tbody>: the runs are sorted by their own line, and a run's entries stay as they are
  const key = run => { const cell = run.rows[0].cells[col], v = cell.dataset.v;
   return v === undefined ? cell.textContent : +v; };
  const runs = [...table.tBodies];
  runs.sort((a, b) => { const x = key(a), y = key(b); return dir * (x < y ? -1 : x > y ? 1 : 0); });
  runs.forEach(run => table.append(run));
};
for (const fold of document.querySelectorAll("button.fold")) fold.onclick = () =>
  fold.setAttribute("aria-expanded", fold.closest("tbody").classList.toggle("open"));
</script>
</body></html>
"""

#: Which way a metric key is better, as the glossary under a table shows it.
ARROWS = {True: "↑", False: "↓", None: ""}

#: The class of each piece of a pretraining cell (`lineage.pretraining_parts`), which sets its
#: color; a checkpoint's file and a declared text read as the config does.
ROLES = {"experiment": "exp", "config": "cfg", "run": "cfg", "checkpoint": "cfg",
         "declared": "cfg", "step": "stp", "none": "non", "": "sep",
         "label": "lab", "facts": "fac", "date": "fac", "note": "fac"}

#: A list of crops is one volume per row up to this many volumes, and set in columns above
#: it: the CellMap task scores 43 crops.
REGION_ROWS = 10

#: What the list of benchmarks calls the tasks ranked on each metric, in the order it shows them.
#: Tasks ranked on any other metric follow, under the metric's own name.
KINDS = {
    "voxel_instance": "Instance segmentation",
    "skeleton_erl": "Neurite tracing",
    "semantic": "Semantic segmentation",
}

#: The tasks that the list of benchmarks shows under "Archived tasks", by name without the
#: version. To move a task in or out, edit this list and run `mia-evals leaderboard`. Only the
#: list changes: an archived task is scored, and its table rendered, like any other.
ARCHIVED = (
    "hemibrain_eb_neuron_instance",
    "lmd_neuron_instance_crop512",
    "lmd_zebrafish_neuron_instance",
    "nisb_base_neurite_tracing",
)
ARCHIVED_TITLE = "Archived tasks"
ARCHIVED_NOTE = "Old tasks, not actively worked on, but users can still submit entries"


def _versions(tables: Sequence[TaskTable]) -> dict[tuple[str, bool], list[TaskTable]]:
    """`tables` by task, tasks in the order they first appear, each task's versions newest first.

    The key is the task and whether its names carry a version; a name without one is a task of
    its own."""
    by_task: dict[tuple[str, bool], list[TaskTable]] = {}
    for table in tables:
        task, number = task_version(table.name)
        by_task.setdefault((task, number is not None), []).append(table)
    for versions in by_task.values():
        versions.sort(key=lambda table: task_version(table.name)[1] or 0, reverse=True)
    return by_task


def _version_links(versions: Sequence[TaskTable], shown: str = "") -> str:
    """A link to each version, as `v2`; the one for the section `shown` is marked as open."""
    links = []
    for table in versions:
        on = " on" if table.name == shown else ""
        links.append(f'<a class="ver{on}" href="#{escape(table.name)}">'
                     f"v{task_version(table.name)[1]}</a>")
    return f'<span class="vers">{"".join(links)}</span>'


def _bold(text: str) -> str:
    """Escaped `text` with markdown's `**strong**` as HTML."""
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escape(text))


def _header(column: Column) -> str:
    """The README's header text; a metric column's `<metric>.` prefix sits on its own line."""
    numeric = ' class="n"' if column.kind in ("rank", "step", "metric") else ""
    prefix, dot, rest = column.header.partition(".")
    if column.kind == "metric" and dot:
        return f'<th{numeric}><span class="pre">{escape(prefix + dot)}</span>{escape(rest)}</th>'
    return f"<th{numeric}>{escape(column.header)}</th>"


def _links(links: tuple[Link, ...]) -> str:
    """The README's links entries: a fileglancer link, `name (missing)`, or the bare path."""
    if not links:
        return "—"
    out = []
    for link in links:
        if link.missing:
            out.append(f'<span class="missing">{escape(link.label)}</span>')
        elif link.url is None:
            out.append(f'<span class="nolink">{escape(link.name)}: '
                       f"<code>{escape(link.path)}</code></span>")
        else:
            out.append(f'<a class="chip" href="{escape(link.url)}">{escape(link.name)}</a>')
    return "".join(out)


def _pieces(parts: Sequence[tuple[str, str]]) -> str:
    """`(role, text)` pieces as spans, each in its role's class."""
    return "".join(f'<span class="{ROLES[role]}">{escape(text)}</span>' for role, text in parts)


def _cell(column: Column, cell: Cell) -> str:
    if column.kind == "pretraining" and cell.parts:
        return f'<td><span class="run">{_pieces(cell.parts)}</span></td>'
    if column.kind in ("model", "pretraining"):
        return f'<td><span class="run">{escape(cell.text)}</span></td>'
    if column.kind == "links":
        return f"<td>{_links(cell.links)}</td>"
    if column.kind == "postprocess":
        return f'<td><span class="tag">{escape(cell.text)}</span></td>'
    if column.kind in ("rank", "step", "metric"):
        data = "" if cell.value is None else f' data-v="{cell.value}"'
        kind = " step" if column.kind == "step" else " best" if cell.best else ""
        return f'<td class="n{kind}"{data}>{escape(cell.text)}</td>'
    return f"<td>{escape(cell.text)}</td>"


def _block(columns: tuple[Column, ...], block: Block) -> str:
    """One run as a `<tbody>`: its own line, which is its best entry and carries the cells that
    describe the run; then, folded away until its name is clicked, each entry of a run of several,
    by scoring route and then by step, the best one marked, and the run's stages."""
    several = len(block.rows) > 1
    top = block.rows[block.best]
    own = []
    for column, c in zip(columns, top.cells, strict=True):
        if column.kind == "model" and (several or block.details):
            count = f'<span class="count">{len(block.rows)} entries</span>' if several else ""
            own.append('<td><button class="fold" type="button" aria-expanded="false">'
                       f'<span class="run">{escape(c.text)}</span></button>{count}</td>')
        else:
            own.append(_cell(column, c))
    rows = [f'<tr class="sum" data-id="{escape(top.identifier)}">{"".join(own)}</tr>']
    for position, row in enumerate(block.rows if several else ()):
        marked = position == block.best
        # An entry leaves the run's cells empty; the best one's mark goes in the last of them.
        empty = {kind: "<td></td>" for kind in RUN_KINDS}
        if marked:
            empty[RUN_KINDS[-1]] = '<td class="mark"></td>'
        cells = "".join(empty.get(column.kind) or _cell(column, c)
                        for column, c in zip(columns, row.cells, strict=True))
        rows.append(f'<tr class="entry{" top" if marked else ""}" '
                    f'data-id="{escape(row.identifier)}">{cells}</tr>')
    if block.details:
        items = "".join(f"<li>{_pieces(line)}</li>" for line in block.details)
        rows.append(f'<tr class="more"><td colspan="{len(columns)}"><ul>{items}</ul></td></tr>')
    return f'<tbody class="block">{"".join(rows)}</tbody>'


def _legend(columns: tuple[Column, ...]) -> str:
    """The metric keys of one table, each with its direction and the metric's description."""
    items, seen = [], set()
    for column in columns:
        if column.kind != "metric" or not column.description:
            continue
        if (column.metric, column.key) in seen:
            continue
        seen.add((column.metric, column.key))
        items.append(f'<div><dt><span class="arrow">{ARROWS[column.higher_is_better]}</span> '
                     f"{escape(column.key)}</dt><dd>{escape(column.description)}</dd></div>")
    if not items:
        return ""
    return f'<div class="legend-gap"></div><dl class="legend card">{"".join(items)}</dl>'


def _crops(kind: str, label: str, volumes: Sequence[str]) -> str:
    """A list of crops under its label and their number, folded away until the label is clicked."""
    items = "".join(f"<li>{escape(volume)}</li>" for volume in volumes)
    columns = ' class="cols"' if len(volumes) > REGION_ROWS else ""
    counted = f"{label.removesuffix(':')} ({len(volumes)}):"
    return (f'<details class="{kind}"><summary>{escape(counted)}</summary>'
            f"<ul{columns}>{items}</ul></details>")


def _group(group: Group) -> str:
    """A group's table, the glossary of its metric keys, then a box of its own for the crops: what
    the rows were scored on and, where the records say, what a model may be fitted on."""
    header = "".join(_header(column) for column in group.columns)
    blocks = "".join(_block(group.columns, block) for block in group.blocks)
    crops = _crops("region", REGION_LABEL, group.region.split("; "))
    if group.fit:
        crops += _crops("fit", FIT_LABEL, group.fit)
    return ('<div class="set">'
            f'<div class="card"><div class="scroll"><table><thead><tr>{header}</tr></thead>'
            f"{blocks}</table></div></div>" + _legend(group.columns)
            + f'<div class="legend-gap"></div><div class="crops card">{crops}</div></div>')


def section(table: TaskTable, versions: Sequence[TaskTable] = ()) -> str:
    """`table` as the task's section of the page; `leaderboard.markdown` writes it as README.md.

    `versions` are the task's versions, `table` among them: the title is then the task's name
    without its version, followed by a link to each version, the one for this section marked."""
    name = escape(table.name)
    task, number = task_version(table.name)
    if versions and number is not None:
        title = (f'<div class="head"><h2 class="mono">{escape(task)}</h2>'
                 f"{_version_links(versions, shown=table.name)}</div>")
    else:
        title = f'<h2 class="mono">{name}</h2>'
    parts = [f'<section id="{name}">{title}',
             f'<p class="note">{escape(LINKS_NOTE)}</p>']
    if not table.groups:
        parts.append(f'<p class="empty">{escape(NO_RECORDS)}</p>')
    else:
        if table.views:
            parts.append(f'<p class="views"><b>Views:</b> <a href="{escape(table.views)}">'
                         f"{escape(VIEWS_TEXT)}</a></p>")
        if table.mixed_regions:
            parts.append(f'<p class="mixed">{_bold(MIXED_REGIONS)}</p>')
        parts.extend(_group(group) for group in table.groups)
    parts.append("</section>")
    return "\n".join(parts)


def _metric(table: TaskTable) -> str:
    """The metric a task ranks on, its tables' first metric column; empty if it has no records."""
    for group in table.groups:
        for column in group.columns:
            if column.kind == "metric":
                return column.metric
    return ""


def _task(task: str, versioned: bool, versions: list[TaskTable]) -> str:
    """A task's row in the list of benchmarks: its name, which opens its newest version, and a
    link to each version. A name without a version is the row alone."""
    newest = versions[0]
    # <wbr>: a name too long for its column wraps after an underscore, not inside a word.
    label = escape(task if versioned else newest.name).replace("_", "_<wbr>")
    links = _version_links(versions) if versioned else ""
    return f'<li><a href="#{escape(newest.name)}"><b>{label}</b></a>{links}</li>'


def _groups(tables: Sequence[TaskTable]) -> str:
    """`tables` as cards, one per ranking: the `KINDS`, then any other metric, then the tasks
    without records. A card lists each task once, with a link to each of its versions."""
    by_ranking: dict[tuple[str, str], list[TaskTable]] = {}
    for table in tables:
        by_ranking.setdefault((_metric(table), table.ranking_key), []).append(table)
    kinds = list(KINDS)

    def position(ranking: tuple[str, str]) -> tuple[bool, int, tuple[str, str]]:
        metric = ranking[0]
        return not metric, kinds.index(metric) if metric in kinds else len(kinds), ranking

    groups = []
    for metric, key in sorted(by_ranking, key=position):
        title = KINDS.get(metric, metric) if metric else NO_RECORDS.rstrip(".")
        ranked = f"<small>ranked by {escape(key)}</small>" if metric else ""
        items = "".join(
            _task(task, versioned, versions)
            for (task, versioned), versions in _versions(by_ranking[metric, key]).items()
        )
        groups.append(f'<div class="group card"><h2>{escape(title)}{ranked}</h2>'
                      f"<ul>{items}</ul></div>")
    return '<div class="groups">\n' + "\n".join(groups) + "\n</div>"


def index(tables: Sequence[TaskTable], archived: Collection[str] = ARCHIVED) -> str:
    """The list of benchmarks: every task once, with a link to each of its versions, under what
    it ranks on. The `archived` tasks come after the others, in cards of the same kind, inside
    a fold that starts closed.

    Shown as the page itself when no task is open, and as the menu above an open one.
    """
    old = [table for table in tables if task_version(table.name)[0] in archived]
    current = [table for table in tables if task_version(table.name)[0] not in archived]
    if not old:
        return _groups(current)
    return (f'{_groups(current)}\n<details class="archived"><summary>'
            f"<b>{escape(ARCHIVED_TITLE)}</b><small>{escape(ARCHIVED_NOTE)}</small></summary>\n"
            f"{_groups(old)}\n</details>")


def render_page(root: Path) -> str:
    """The list of benchmarks and every task's section, each section from the same `table.build`
    as that task's README.md."""
    shares = default_shares()
    def by_task(name: str) -> tuple[str, int]:
        task, number = task_version(name)
        return task, number or 0

    # By task, then version, so a task's row comes before its variants' (`<task>_crop512`).
    tables = [build(task, load_task(root, task), views_link(root, task), shares)
              for task in sorted(task_names(root), key=by_task)]
    versions = {table.name: group for group in _versions(tables).values() for table in group}
    body = "\n".join(section(table, versions[table.name]) for table in tables)
    return PAGE.replace("__NAV__", index(tables)).replace("__BODY__", body)

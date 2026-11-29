"""The "Atlas" tab: the cardiovascular intervention ranking of POST /atlas/rank, for demos.

Pick a sex, the contributing LinAge2 PC groups (those whose rows list a cardiovascular disease) and a risk window; the tab
shows the two sections (approved treatments, investigational options) as tables, each item's plain-language explanation
(core/atlas_explain.py) as an expandable block, and the candidates that were not scored with the reason.

It runs the same ranker as the HTTP route, the same way: `run_offloaded("atlas_rank", ...)` around
`core.atlas_ranker.rank_atlas_outcome`, so the numbers and the explanation are the route's. A failure (no PeTTa, no DrugAge
build, a timeout) is shown as the ranker's own message, never a traceback.
"""
from __future__ import annotations

import html
import re
from pathlib import Path
from typing import Optional

import gradio as gr

from core import atlas_ranker as ar
from core import pln_runner
from core.atlas_explain import plain
from core.executor import PLNExecutionTimeout, PLNOverloaded, PLNWorkerCrashed, run_offloaded

DISEASE = "CardiovascularDisease"
WINDOWS = {"Both windows": None, "Early": "early", "Late": "late"}
HEADERS = ["Rank", "Name", "Score", "Evidence kinds"]

_PC_FILE = pln_runner.ATLAS_DATA_FILES[0]          # atlas_linage2_pc.metta
_ASSOC_RE = re.compile(r"^\(PCAssociatedDisease\s+(PC\d+[MF])\s+\S+\s+([A-Za-z0-9_]+)\)", re.M)
_INHERIT_RE = re.compile(r"^\(Inheritance\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\)", re.M)


def _pc_text(data_dir: Optional[Path] = None) -> str:
    base = data_dir or ar.ATLAS_DATA_DIR
    path = (Path(base) / _PC_FILE) if base is not None else next(p for p in pln_runner.atlas_stack() if p.name == _PC_FILE)
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def pc_choices(sex: str, data_dir: Optional[Path] = None) -> list[str]:
    """The PC groups of `sex` with a row that lists a cardiovascular disease (CardiovascularDisease or a subtype by
    Inheritance), read from the knowledge base's PC layer, by PC number."""
    text = _pc_text(data_dir)
    cvd = {DISEASE}
    children: dict[str, set[str]] = {}
    for child, parent in _INHERIT_RE.findall(text):
        children.setdefault(parent, set()).add(child)
    frontier = [DISEASE]
    while frontier:
        for c in children.get(frontier.pop(), ()):
            if c not in cvd:
                cvd.add(c)
                frontier.append(c)
    groups = {g for g, d in _ASSOC_RE.findall(text) if d in cvd and g.endswith(sex)}
    return sorted(groups, key=lambda g: int(g[2:-1]))


def _rows(items: list[dict], section: str) -> list[list]:
    return [[it["section_rank"], it.get("display_name") or it["name"], round(float(it["score"]), 3),
             ", ".join(it.get("evidence_kinds") or ())]
            for it in items if it["section"] == section]


def _explanations_html(items: list[dict]) -> str:
    """One expandable <details> block per item, treatments first."""
    out = []
    for section, title in (("treatment", "Treatments"), ("investigational", "Investigational")):
        block = [it for it in items if it["section"] == section]
        if not block:
            continue
        out.append(f"<h4>{title}</h4>")
        for it in block:
            exp = it.get("explanation") or {}
            name = html.escape(it.get("display_name") or it["name"])
            bullets = "".join(f"<li>{html.escape(b)}</li>" for b in exp.get("bullets", ()))
            out.append(f"<details><summary><b>{it['section_rank']}. {name}</b> (score {float(it['score']):.2f})</summary>"
                       f"<p>{html.escape(exp.get('summary', ''))}</p><ul>{bullets}</ul></details>")
    return "\n".join(out) or "<p><i>No ranked items.</i></p>"


def _not_scored_md(entries: list[dict]) -> str:
    if not entries:
        return "_Every candidate in the pool was scored._"
    return "\n".join(f"- **{e.get('display_name') or e['name']}**: {e.get('explanation') or e.get('reason')}"
                     for e in entries)


def _empty(message: str):
    return message, [], [], "", ""


def on_rank(sex: str, groups: Optional[list[str]], window_label: str):
    """(status, treatment rows, investigational rows, explanations HTML, not-scored Markdown) for one request."""
    groups = list(groups or ())
    if not groups:
        return _empty("Pick at least one PC group.")
    payload = {"disease": DISEASE, "sex": sex, "pc_groups": groups, "risk_window": WINDOWS.get(window_label),
               "candidates": None, "trace_level": 0, "require_complete": False}
    try:
        ar.AtlasRequest.from_dict(payload).validate()
        outcome = run_offloaded("atlas_rank", {"request": payload}, lambda: ar.rank_atlas_outcome(payload))
    except ar.AtlasError as exc:
        return _empty(f"**The ranker refused the request** ({exc.code}): {exc.message}")
    except (PLNOverloaded, PLNExecutionTimeout, PLNWorkerCrashed) as exc:
        return _empty(f"**The ranking did not run**: {exc}")
    except Exception as exc:                     # noqa: BLE001 - a demo shows the message, never a traceback
        return _empty(f"**The ranking failed**: {type(exc).__name__}: {exc}")
    if not outcome.get("ok"):
        err = outcome.get("error") or {}
        return _empty(f"**The ranker could not answer** ({err.get('code', 'error')}): {err.get('message', '')}")
    r = outcome["response"]
    items = r.get("items", [])
    windows = ", ".join(plain(w) for w in r.get("windows", ()))
    status = (f"**{len(items)} ranked, {len(r.get('not_scored', []))} not scored** for {plain(r['disease_symbol'])}, "
              f"{', '.join(r['pc_groups'])} ({windows}). Engine: {r['engine']['runtime']} / {r['engine']['chainer']}, "
              f"kb `{r['engine']['kb_version'][:12]}`.")
    if not r["engine"].get("complete", True):
        status += " **Some derivations did not complete; those items are scored from the routes found.**"
    return (status, _rows(items, "treatment"), _rows(items, "investigational"), _explanations_html(items),
            _not_scored_md(r.get("not_scored", [])))


def build_tab() -> None:
    """Lay out the tab inside the caller's `gr.Tabs()` context and wire it."""
    gr.Markdown(
        "## Intervention Atlas (cardiovascular disease)\n"
        "Candidate interventions ranked by PLN truth values (the `POST /atlas/rank` ranker, on PeTTa with the pln chainer). "
        "Each item's explanation names the studies behind its score and what lowered it. Research demo: not medical advice."
    )
    first = pc_choices("M")
    with gr.Row():
        sex = gr.Radio(["M", "F"], value="M", label="Sex")
        groups = gr.Dropdown(choices=first, value=first[:1], multiselect=True, label="PC groups (strongest first)",
                             info="LinAge2 PC groups whose rows list a cardiovascular disease.")
        window = gr.Radio(list(WINDOWS), value="Both windows", label="Risk window")
        run = gr.Button("Rank", variant="primary")
    status = gr.Markdown("_Pick the PC groups and press **Rank**._")
    with gr.Row():
        treatments = gr.Dataframe(headers=HEADERS, value=[], label="Treatments (approved for the disease)",
                                  interactive=False, wrap=True)
        investigational = gr.Dataframe(headers=HEADERS, value=[], label="Investigational", interactive=False, wrap=True)
    with gr.Accordion("Why each item ranks where it does", open=True):
        explanations = gr.HTML("")
    with gr.Accordion("Not scored", open=False):
        not_scored = gr.Markdown("")

    def _on_sex(s: str):
        choices = pc_choices(s)
        return gr.update(choices=choices, value=choices[:1])

    sex.change(_on_sex, inputs=sex, outputs=groups)
    run.click(on_rank, inputs=[sex, groups, window],
              outputs=[status, treatments, investigational, explanations, not_scored], concurrency_limit=2)

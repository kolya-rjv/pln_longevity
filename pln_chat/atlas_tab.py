"""The "Atlas" tab: the cardiovascular intervention ranking of POST /atlas/rank, for demos.

Pick a sex, the contributing LinAge2 PC groups (those whose rows list a cardiovascular disease) and a risk window; the tab
shows the two sections (approved treatments, investigational options) as tables, each item's plain-language explanation
(core/atlas_explain.py) as an expandable block, and the candidates that were not scored with the reason.

A rule set other than today's can be picked (the request's `tv_policy`, `tv_k` and `tv_two_sided`, pln_chat/API.md
"Truth-value policies"). The two section tables and the explanations stay the default ranking; the picked rule set's order
is a third table beside them, with each item's default rank and how far it moved.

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
#: the rule sets a request may name (`core.tv_policy.REQUEST_POLICIES`), by the label the tab shows
POLICIES = {"Ours today (product, 0.9 per extra hop)": "legacy",
            "lib_pln Modus Ponens": "libpln",
            "PeTTaChainer formulas (beta_variance, k below)": "beta_variance",
            "Confidence at Uptake, deduction policy v1": "uptake_v1"}
DEFAULT_POLICY_LABEL = next(iter(POLICIES))
#: the only rule set whose k is a parameter; the others are defined at k = 1 and refuse another
K_POLICY = "beta_variance"
DEFAULT_K = 800
POLICY_HEADERS = ["Rank", "Name", "Section", "Score", "Default rank", "Default score", "Moved"]
POLICY_IDLE = "_Pick a rule set other than today's to see its order beside the default one._"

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


def _policy_rows(items: list[dict]) -> list[list]:
    """The items the rule set valued, in its order: its rank and score beside the default ones. "Moved" is the default
    rank minus the rule set's, so a positive number is a move up the list."""
    rows = []
    for it in items:
        block = it.get("tv_policy") or {}
        if "score" not in block:                  # the record could not be valued: named in the summary, in no order
            continue
        rows.append([block["rank"], it.get("display_name") or it["name"], it["section"], round(float(block["score"]), 3),
                     it["rank"], round(float(it["score"]), 3), it["rank"] - block["rank"]])
    return sorted(rows, key=lambda row: row[0])


def _policy_md(summary: dict, items: list[dict]) -> str:
    """What the rule set was and how far its order is from the default one, from the response's `tv_policy`."""
    policy, cmp_ = summary.get("policy") or {}, summary.get("comparison") or {}
    shown = {it["name"]: it.get("display_name") or it["name"] for it in items}
    tau = cmp_.get("kendall_tau")
    k = policy.get("k")
    parts = [f"**Rule set `{policy.get('label', '?')}`**" + (f" (k = {k:g})." if isinstance(k, (int, float)) else "."),
             f"{cmp_.get('moved', 0)} of {cmp_.get('n', 0)} items change rank, the largest move is "
             f"{cmp_.get('max_rank_change', 0)} places" + (f", Kendall tau {tau:.3f}." if tau is not None else ".")]
    entered, left = cmp_.get("top10_entered") or [], cmp_.get("top10_left") or []
    if entered or left:
        parts.append(f"Top 10: in {', '.join(shown.get(n, n) for n in entered) or 'none'}; "
                     f"out {', '.join(shown.get(n, n) for n in left) or 'none'}.")
    elif cmp_.get("top10_changed"):
        parts.append("Top 10: the same names in another order.")
    else:
        parts.append("Top 10: unchanged.")
    two = summary.get("two_sided")
    if two:
        parts.append(f"{two['links_valued_from_counts']} links of {two['items_with_a_link_from_counts']} items are valued "
                     f"from their trial's two arms ({two['trials']} trials on file).")
    errors = summary.get("errors") or []
    if errors:
        parts.append(f"**Not valued under this rule set:** {', '.join(shown.get(e['name'], e['name']) for e in errors)}.")
    formulas = policy.get("formulas") or {}
    if formulas.get("route"):
        parts.append(f"\n\n_Route:_ {formulas['route']}  \n_Combining:_ {formulas.get('combine', '')}")
    return " ".join(parts)


def _empty(message: str):
    return message, [], [], "", "", POLICY_IDLE, []


def on_rank(sex: str, groups: Optional[list[str]], window_label: str):
    """(status, treatment rows, investigational rows, explanations HTML, not-scored Markdown) for one request, under
    today's rule set."""
    return on_rank_policy(sex, groups, window_label)[:5]


def on_rank_policy(sex: str, groups: Optional[list[str]], window_label: str, policy_label: str = DEFAULT_POLICY_LABEL,
                   k: Optional[float] = None, two_sided: bool = False):
    """`on_rank`'s five values, then the picked rule set's summary (Markdown) and its order (rows of POLICY_HEADERS).
    `k` is sent only for the rule set that takes one and `two_sided` only with a rule set other than today's (the tab
    greys both out otherwise); the ranker refuses any other combination."""
    groups = list(groups or ())
    if not groups:
        return _empty("Pick at least one PC group.")
    payload = {"disease": DISEASE, "sex": sex, "pc_groups": groups, "risk_window": WINDOWS.get(window_label),
               "candidates": None, "trace_level": 0, "require_complete": False}
    policy = POLICIES.get(policy_label, policy_label)
    if policy != "legacy":
        payload["tv_policy"] = policy
        if policy == K_POLICY and k is not None:
            payload["tv_k"] = k
        if two_sided:
            payload["tv_two_sided"] = True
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
    summary = r.get("tv_policy")
    return (status, _rows(items, "treatment"), _rows(items, "investigational"), _explanations_html(items),
            _not_scored_md(r.get("not_scored", [])), _policy_md(summary, items) if summary else POLICY_IDLE,
            _policy_rows(items) if summary else [])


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
    with gr.Row():
        policy = gr.Dropdown(list(POLICIES), value=DEFAULT_POLICY_LABEL, label="Rule set",
                             info="How a route's links become one truth value. The tables below always show today's; "
                                  "another rule set is shown beside them.")
        k = gr.Number(value=DEFAULT_K, minimum=0, label="k (observations that give confidence 0.5)", interactive=False,
                      info="PeTTaChainer formulas only: its default is 800, lib_pln's is 1.")
        two_sided = gr.Checkbox(value=False, label="Value two-arm trials from their counts", interactive=False,
                                info="46 links have both arms' events and sizes. Needs a rule set other than today's.")
    status = gr.Markdown("_Pick the PC groups and press **Rank**._")
    with gr.Row():
        treatments = gr.Dataframe(headers=HEADERS, value=[], label="Treatments (approved for the disease)",
                                  interactive=False, wrap=True)
        investigational = gr.Dataframe(headers=HEADERS, value=[], label="Investigational", interactive=False, wrap=True)
    with gr.Accordion("The same routes under the picked rule set", open=True):
        policy_summary = gr.Markdown(POLICY_IDLE)
        policy_table = gr.Dataframe(headers=POLICY_HEADERS, value=[], label="Order under the picked rule set",
                                    interactive=False, wrap=True)
    with gr.Accordion("Why each item ranks where it does", open=True):
        explanations = gr.HTML("")
    with gr.Accordion("Not scored", open=False):
        not_scored = gr.Markdown("")

    def _on_sex(s: str):
        choices = pc_choices(s)
        return gr.update(choices=choices, value=choices[:1])

    def _on_policy(label: str):
        name = POLICIES.get(label, label)
        other = name != "legacy"
        return (gr.update(interactive=name == K_POLICY),
                gr.update(interactive=other, **({} if other else {"value": False})))

    sex.change(_on_sex, inputs=sex, outputs=groups)
    policy.change(_on_policy, inputs=policy, outputs=[k, two_sided])
    run.click(on_rank_policy, inputs=[sex, groups, window, policy, k, two_sided],
              outputs=[status, treatments, investigational, explanations, not_scored, policy_summary, policy_table],
              concurrency_limit=2)

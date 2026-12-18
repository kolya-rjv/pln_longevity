"""The "Atlas" tab: the cardiovascular intervention ranking of POST /atlas/rank, for demos.

Pick a sex, the contributing LinAge2 PC groups (those whose rows list a cardiovascular disease) and a risk window; the tab
shows the two sections (approved treatments, investigational options) as tables, each item's plain-language explanation
(core/atlas_explain.py) as an expandable block, and the candidates that were not scored with the reason.

A rule set other than today's can be picked (the request's `tv_policy`, `tv_k` and `tv_two_sided`, pln_chat/API.md
"Truth-value policies"). The two section tables and the explanations then follow the picked rule set's order and scores,
with each item's rank and score under today's rules, and how far it moved, beside them; the status line says how far the
two orders are apart. With today's rule set picked the tab is as it was before the choice existed.

With a derivation level above "Off" (the request's `trace_level`), each item's block also holds how its score was derived:
the links it starts from as the knowledge base stores them, every route with its truth value, both conclusions and the
score, and the chainer's own trace (core/pln_trace.py), all under the picked rule set with today's numbers beside them.
Nothing in it is computed here: every number is read from the response.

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
from core.pln_trace import LEVEL_LABELS, render_trace, unavailable_reason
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
POLICY_HEADERS = ["Rank", "Name", "Score", "Rank today", "Score today", "Moved", "Evidence kinds"]
#: the derivation shown when the tab opens: the route, the rule applied at every step and the read-out
DEFAULT_TRACE_LEVEL = 2

_PC_FILE = pln_runner.ATLAS_DATA_FILES[0]          # atlas_linage2_pc.metta
_ASSOC_RE = re.compile(r"^\(PCAssociatedDisease\s+(PC\d+[MF])\s+\S+\s+([A-Za-z0-9_]+)\)", re.M)
_MECH_RE = re.compile(r"^\(PCMechanism\s+(PC\d+[MF])\s+\S+\s+([A-Za-z0-9_]+)\)", re.M)
_MECH_TEXT_RE = re.compile(r'^\(MechanismText\s+([A-Za-z0-9_]+)\s+"([^"]*)"\)', re.M)
LABEL_WIDTH = 72                                   # characters of a dropdown label, the PC id included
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


def pc_labelled_choices(sex: str, data_dir: Optional[Path] = None) -> list[tuple[str, str]]:
    """`pc_choices` as Gradio (label, value) pairs: the value is the bare group id, the label adds the mechanisms the
    group's rows list in the PC layer ("PC1M - vascular aging, inflammation"), cut at a word to LABEL_WIDTH. A group with
    no mechanism atom (its rows call the mechanism indeterminate) says so."""
    groups = pc_choices(sex, data_dir)
    text = _pc_text(data_dir)
    names = dict(_MECH_TEXT_RE.findall(text))
    listed: dict[str, list[str]] = {}
    for g, m in _MECH_RE.findall(text):
        name = names.get(m) or plain(m)
        if name.lower() not in (n.lower() for n in listed.setdefault(g, [])):
            listed[g].append(name)
    pairs = []
    for g in groups:
        label = g
        for name in listed.get(g, ()):
            candidate = f"{label}{' — ' if label == g else ', '}{name}"
            if len(candidate) > LABEL_WIDTH:
                label = label + "…" if label != g else label
                break
            label = candidate
        pairs.append((label if label != g else f"{g} — no mechanism listed", g))
    return pairs


def relevance_line(response: dict) -> str:
    """One line for the status text: the mechanisms and biomarkers the chosen PC groups made relevant for this request,
    read from the ranker's response (its `relevant_mechanisms` and `relevant_biomarkers`)."""
    def words(key: str) -> str:
        return ", ".join(dict.fromkeys(plain(x) for x in response.get(key) or ())) or "none"
    return (f"Relevant for {', '.join(response.get('pc_groups') or ())}: mechanisms {words('relevant_mechanisms')}; "
            f"biomarkers {words('relevant_biomarkers')}.")


def _picked(item: dict) -> Optional[dict]:
    """The item's block under the picked rule set, when it was valued under one."""
    block = item.get("tv_policy") or {}
    return block if "score" in block else None


def _in_order(items: list[dict], section: str, picked: bool) -> list[dict]:
    """The section's items in the order shown: today's, or the picked rule set's (an item it could not value is last)."""
    block = [it for it in items if it["section"] == section]
    if not picked:
        return block
    return sorted(block, key=lambda it: (_picked(it) is None, (_picked(it) or it)["section_rank"]))


def _rows(items: list[dict], section: str, picked: bool = False) -> list[list]:
    """The section's table. Under today's rule set: rows of HEADERS. Under a picked one: rows of POLICY_HEADERS, in its
    order and with its scores, then the rank and score under today's rules; "Moved" is today's rank minus the rule
    set's, so a positive number is a move up. An item the rule set could not value has no row (the status names it)."""
    rows = []
    for it in _in_order(items, section, picked):
        name, kinds = it.get("display_name") or it["name"], ", ".join(it.get("evidence_kinds") or ())
        if not picked:
            rows.append([it["section_rank"], name, round(float(it["score"]), 3), kinds])
        elif _picked(it):
            block = _picked(it)
            rows.append([block["section_rank"], name, round(float(block["score"]), 3), it["section_rank"],
                         round(float(it["score"]), 3), it["section_rank"] - block["section_rank"], kinds])
    return rows


def _n(x) -> str:
    return "?" if x is None else f"{float(x):.4g}"


def _stv(s, c) -> str:
    return f"(stv {_n(s)} {_n(c)})"


def _code(text) -> str:
    return f"<code>{html.escape(str(text))}</code>"


def _all_routes(block: dict) -> list[tuple[dict, str]]:
    """An item's (or its `tv_policy` block's) routes with a note for the animal-lifespan ones, which end at Mortality."""
    animal = block.get("animal_lifespan") or {}
    note = "" if animal.get("in_score") else "not in the score: the request's PC rows do not list the disease as a cause of death"
    return [(r, "") for r in block.get("routes") or ()] + [(r, note) for r in animal.get("routes") or ()]


def _route_key(route: dict) -> tuple:
    return tuple(route.get("nodes") or ()), tuple(route.get("stamp") or ())


def _link_note(e: dict) -> str:
    """Where a link's truth value comes from, in the response's own words."""
    if e.get("rows"):
        bits = [f"pooled at request time from {len(e['rows'])} DrugAge row(s) of {len(e.get('papers') or ())} paper(s)"]
    elif e.get("kind") == "translation":
        bits = ["the animal-to-human step, a rule of this application"]
    else:
        bits = [str(e["tier"])] if e.get("tier") else []
    if e.get("file"):
        bits.append(str(e["file"]))
    studies = [str(s) for s in (e.get("study") or e.get("papers") or ())]
    if studies:
        bits.append("studies: " + ", ".join(studies))
    return "; ".join(bits)


def _statements_html(item: dict, label: Optional[str]) -> str:
    """The links the item's routes start from, each once, in the knowledge base's form. With a trace, the implication the
    chainer reasons on stands under each; with two-arm counts, what the picked rule set read the link as."""
    implications: dict[tuple, dict] = {}
    for c in (item.get("trace") or {}).get("conclusions") or ():
        for step in c.get("steps") or ():
            for rule in step.get("rules") or ():
                for premise in rule.get("premises") or ():
                    if str(premise.get("term", "")).startswith("(Implication"):
                        implications.setdefault((step.get("from"), step.get("to")), premise)
    counted = {(r.get("from"), r.get("to"), r.get("sign")): r
               for r in ((item.get("tv_policy") or {}).get("two_sided") or {}).get("links") or ()}
    seen, rows = set(), []
    for route, _note in _all_routes(item):
        for e in route.get("evidence") or ():
            key = (e.get("from"), e.get("to"), e.get("sign"))
            if key in seen:
                continue
            seen.add(key)
            lines = [_code(f"(Effect {e.get('from')} {e.get('to')} {e.get('sign')} {_stv(e.get('strength'), e.get('confidence'))})")]
            note = _link_note(e)
            if note:
                lines.append(html.escape(note))
            imp = implications.get((e.get("from"), e.get("to")))
            if imp:
                lines.append("the chainer reasons on " + _code(f"{imp['term']} {_stv(*imp['level1'])}"))
            swap = counted.get(key)
            if swap and label:
                obs = swap.get("observations") or {}
                lines.append(f"under {_code(label)}, from the two arms of PMID {html.escape(str(swap.get('pmid')))} "
                             f"({html.escape(str(obs.get('treated', '?')))} treated, "
                             f"{html.escape(str(obs.get('comparison', '?')))} comparison): "
                             + _code(_stv(*swap["from_counts"])))
            rows.append("<li>" + "<br>".join(lines) + "</li>")
    return "<ul>" + "".join(rows) + "</ul>" if rows else "<p><i>No link recorded.</i></p>"


def _routes_table_html(item: dict, label: Optional[str]) -> str:
    """Every route with its truth value: today's and, with a rule set picked, that rule set's. "Merged" marks the routes
    a side's revision took; the others share a study with a stronger route of that side."""
    under = {_route_key(r): r for r, _ in _all_routes(item.get("tv_policy") or {})} if label else {}
    head = ["Route", "Direction", "Links", "Today's rules", "Merged"]
    if label:
        head += [html.escape(label), "Merged"]
    rows = []
    for route, note in _all_routes(item):
        direction = {"Neg": "protective", "Pos": "harmful"}.get(route.get("sign"), str(route.get("sign")))
        cells = [" → ".join(html.escape(str(n)) for n in route.get("nodes") or ()) + (f"<br><i>{html.escape(note)}</i>" if note else ""),
                 direction,
                 " · ".join(f"({_n(e.get('strength'))}, {_n(e.get('confidence'))})" for e in route.get("evidence") or ()),
                 f"({_n(route.get('strength'))}, {_n(route.get('confidence'))})", "yes" if route.get("combined") else "no"]
        if label:
            u = under.get(_route_key(route))
            if u is None:
                cells += ["not valued", ""]
            else:
                tv = f"({_n(u.get('strength'))}, {_n(u.get('confidence'))})"
                if u.get("strength_range"):
                    tv += f"<br>strength in [{_n(u['strength_range'][0])}, {_n(u['strength_range'][1])}]"
                cells += [tv, "yes" if u.get("combined") else "no"]
        rows.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    if not rows:
        return "<p><i>No route.</i></p>"
    return ('<div style="overflow-x:auto"><table><thead><tr>' + "".join(f"<th>{h}</th>" for h in head)
            + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")


def _side_text(side: Optional[dict]) -> str:
    if not side:
        return "no route, so 0"
    how = (f"the revision of {(side.get('revision') or {}).get('routes', '?')} independent routes"
           if side.get("read_out") == "revision"
           else "its best route, " + " → ".join(html.escape(str(n)) for n in (side.get("best_route") or {}).get("nodes") or ()))
    nulls = side.get("null_revision") or {}
    taken = (nulls.get("revision" if side.get("read_out") == "revision" else "best_route") or {}).get("nulls") or []
    if taken:
        how += f", revised with {len(taken)} null trial(s) ({html.escape(', '.join(map(str, taken)))})"
    return f"{_code(_stv(side.get('strength'), side.get('confidence')))}, value {_n(side.get('value'))}: {how}"


def _conclusions_html(item: dict, disease: str, label: Optional[str]) -> str:
    """Both conclusions and the score. The protective one says the item lowers the disease, the harmful one that it
    raises it; they are derived apart, from routes of opposite sign, and neither is the other's complement."""
    name = html.escape(str(item["name"]))
    blocks = [("Today's rules", item, item.get("score"))]
    if label:
        block = item.get("tv_policy") or {}
        blocks.append((label, block, block.get("score")))
    out = []
    for title, block, score in blocks:
        if "error" in block:
            out.append(f"<p><b>{html.escape(title)}</b>: not valued ({html.escape(str(block['error']))})</p>")
            continue
        protective, harmful = block.get("protective"), block.get("harmful")
        vn = (protective or {}).get("value", 0.0)
        vp = (harmful or {}).get("value", 0.0)
        out.append(f"<p><b>{html.escape(title)}</b></p><ul>"
                   f"<li>Protective, {_code(f'{name} lowers {html.escape(disease)}')}: {_side_text(protective)}</li>"
                   f"<li>Harmful, {_code(f'{name} raises {html.escape(disease)}')}: {_side_text(harmful)}</li>"
                   f"<li>Score = protective value − harmful value = {_n(vn)} − {_n(vp)} = <b>{_n(score)}</b></li></ul>")
    return "".join(out)


def _markdown_html(text: str) -> str:
    """The trace renderer's Markdown as HTML; raw HTML in it is escaped, not passed through."""
    from markdown_it import MarkdownIt
    return MarkdownIt("commonmark", {"html": False}).render(text)


def _derivation_html(item: dict, disease: str, label: Optional[str], level: int) -> str:
    """How the item's score was derived: its starting links, its routes, both conclusions and the chainer's trace."""
    trace = _markdown_html(render_trace(item.get("trace"), level, unavailable_reason()))
    return ("<details open><summary>PLN statements and derivation"
            + (f" (today's rules and {_code(label)})" if label else " (today's rules)") + "</summary>"
            "<p><b>Links the routes start from</b>, as stored</p>" + _statements_html(item, label)
            + "<p><b>Routes</b>: each route's (strength, confidence), and whether the side's revision merged it</p>"
            + _routes_table_html(item, label)
            + "<p><b>Conclusions</b></p>" + _conclusions_html(item, disease, label)
            + "<p><b>The chainer's trace</b></p>" + trace + "</details>")


def _explanations_html(items: list[dict], disease: str = DISEASE, label: Optional[str] = None, level: int = 0) -> str:
    """One expandable <details> block per item, treatments first. With a rule set picked (`label`), the blocks are in its
    order and each heading gives its rank and score, then today's. With `level` above 0 each block also holds the item's
    derivation (`_derivation_html`)."""
    out = []
    if level > 0 and items:
        out.append("<p><i>Click a name to open its explanation and its PLN derivation: the stored links, the routes, both "
                   "conclusions and the chainer's trace. The first one is open.</i></p>")
    first = True
    for section, title in (("treatment", "Treatments"), ("investigational", "Investigational")):
        block = _in_order(items, section, bool(label))
        if not block:
            continue
        out.append(f"<h4>{title}</h4>")
        for it in block:
            opened = "<details open>" if level > 0 and first else "<details>"
            first = False
            exp = it.get("explanation") or {}
            name = html.escape(it.get("display_name") or it["name"])
            bullets = "".join(f"<li>{html.escape(b)}</li>" for b in exp.get("bullets", ()))
            today = f"score {float(it['score']):.2f}"
            if not label:
                head, lead = f"<b>{it['section_rank']}. {name}</b> ({today})", ""
            else:                                 # the plain-language text is written from today's numbers: say so
                under, lead = _picked(it), "<i>Under today's rules:</i> "
                head = (f"<b>{under['section_rank']}. {name}</b> (score {float(under['score']):.2f} under "
                        f"{html.escape(label)}; today {it['section_rank']}., {today})" if under
                        else f"<b>{name}</b> (not valued under {html.escape(label)}; today {it['section_rank']}., {today})")
            out.append(f"{opened}<summary>{head}</summary>"
                       f"<p>{lead}{html.escape(exp.get('summary', ''))}</p><ul>{bullets}</ul>"
                       + (_derivation_html(it, disease, label, level) if level > 0 else "") + "</details>")
    return "\n".join(out) or "<p><i>No ranked items.</i></p>"


def _not_scored_md(entries: list[dict]) -> str:
    if not entries:
        return "_Every candidate in the pool was scored._"
    return "\n".join(f"- **{e.get('display_name') or e['name']}**: {e.get('explanation') or e.get('reason')}"
                     for e in entries)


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
    return message, [], [], "", ""


def on_rank(sex: str, groups: Optional[list[str]], window_label: str):
    """(status, treatment rows, investigational rows, explanations HTML, not-scored Markdown) for one request, under
    today's rule set."""
    return on_rank_policy(sex, groups, window_label)


def on_rank_policy(sex: str, groups: Optional[list[str]], window_label: str, policy_label: str = DEFAULT_POLICY_LABEL,
                   k: Optional[float] = None, two_sided: bool = False, trace_level: Optional[int] = 0):
    """`on_rank`'s five values under the picked rule set: the tables (rows of POLICY_HEADERS) and the explanations follow
    its order, with today's rank and score beside each, and the status says how far the two orders are apart. Under
    today's rule set they are `on_rank`'s. `k` is sent only for the rule set that takes one and `two_sided` only with a rule set other than today's (the tab
    greys both out otherwise); the ranker refuses any other combination. `trace_level` (core.pln_trace.LEVEL_LABELS) asks
    for each item's derivation and puts it in the item's block."""
    groups = list(groups or ())
    if not groups:
        return _empty("Pick at least one PC group.")
    level = max(0, min(3, int(trace_level or 0)))
    payload = {"disease": DISEASE, "sex": sex, "pc_groups": groups, "risk_window": WINDOWS.get(window_label),
               "candidates": None, "trace_level": level, "require_complete": False}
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
    status += "\n\n" + relevance_line(r)
    if not r["engine"].get("complete", True):
        status += " **Some derivations did not complete; those items are scored from the routes found.**"
    summary = r.get("tv_policy")
    label = ((summary or {}).get("policy") or {}).get("label")
    if summary:
        status += "\n\n" + _policy_md(summary, items)
    return (status, _rows(items, "treatment", bool(summary)), _rows(items, "investigational", bool(summary)),
            _explanations_html(items, str(r.get("disease_symbol") or DISEASE), label, level),
            _not_scored_md(r.get("not_scored", [])))


def build_tab() -> None:
    """Lay out the tab inside the caller's `gr.Tabs()` context and wire it."""
    gr.Markdown(
        "## Intervention Atlas (cardiovascular disease)\n"
        "Candidate interventions ranked by PLN truth values (the `POST /atlas/rank` ranker, on PeTTa with the pln chainer). "
        "Each item's explanation names the studies behind its score and what lowered it. Research demo: not medical advice."
    )
    first = pc_labelled_choices("M")
    with gr.Row():
        sex = gr.Radio(["M", "F"], value="M", label="Sex")
        groups = gr.Dropdown(choices=first, value=[v for _, v in first[:1]], multiselect=True, label="PC groups (strongest first)",
                             info="LinAge2 PC groups whose rows list a cardiovascular disease.")
        window = gr.Radio(list(WINDOWS), value="Both windows", label="Risk window")
        run = gr.Button("Rank", variant="primary")
    with gr.Row():
        policy = gr.Dropdown(list(POLICIES), value=DEFAULT_POLICY_LABEL, label="Rule set",
                             info="How a route's links become one truth value. The tables and explanations below follow "
                                  "the picked rule set, with today's rank beside each item.")
        k = gr.Number(value=DEFAULT_K, minimum=0, label="k (observations that give confidence 0.5)", interactive=False,
                      info="PeTTaChainer formulas only: its default is 800, lib_pln's is 1.")
        two_sided = gr.Checkbox(value=False, label="Value two-arm trials from their counts", interactive=False,
                                info="46 links have both arms' events and sizes. Needs a rule set other than today's.")
        trace = gr.Dropdown(choices=list(LEVEL_LABELS), value=DEFAULT_TRACE_LEVEL, label="PLN derivation",
                            info="Under each item: its starting links, its routes, both conclusions and the chainer's "
                                 "trace, under the picked rule set.")
    status = gr.Markdown("_Pick the PC groups and press **Rank**._")
    # one under the other: with a rule set picked a table has seven columns, too many for half the width
    treatments = gr.Dataframe(headers=HEADERS, value=[], label="Treatments (approved for the disease)",
                              interactive=False, wrap=True)
    investigational = gr.Dataframe(headers=HEADERS, value=[], label="Investigational", interactive=False, wrap=True)
    with gr.Accordion("Why each item ranks where it does, with its PLN derivation", open=True):
        explanations = gr.HTML("")
    with gr.Accordion("Not scored", open=False):
        not_scored = gr.Markdown("")

    def _on_sex(s: str):
        choices = pc_labelled_choices(s)
        return gr.update(choices=choices, value=[v for _, v in choices[:1]])

    def _on_policy(label: str):
        name = POLICIES.get(label, label)
        other = name != "legacy"
        return (gr.update(interactive=name == K_POLICY),
                gr.update(interactive=other, **({} if other else {"value": False})))

    sex.change(_on_sex, inputs=sex, outputs=groups)
    policy.change(_on_policy, inputs=policy, outputs=[k, two_sided])
    def _on_run(*inputs):
        text, treated, other, blocks, skipped = on_rank_policy(*inputs)
        headers = POLICY_HEADERS if any(len(row) == len(POLICY_HEADERS) for row in treated + other) else HEADERS
        return (text, gr.update(headers=headers, value=treated), gr.update(headers=headers, value=other), blocks, skipped)

    # The event keeps the name it had before the rule-set inputs: a caller of /gradio_api/run/on_rank, and the request
    # log's tests, find it by that name, not by the wrapper's.
    run.click(_on_run, api_name="on_rank", inputs=[sex, groups, window, policy, k, two_sided, trace],
              outputs=[status, treatments, investigational, explanations, not_scored], concurrency_limit=2)

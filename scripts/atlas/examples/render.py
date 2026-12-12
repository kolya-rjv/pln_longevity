"""What both pages share: how a number, a table, an atom and a study record are written, and the rule sets compared.

Every figure a page shows passes through `num` or `count`, so the test can read it back.
"""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence

from .common import K_VALUES, STUDY_NAMES, read_atom, unquote

from core import tv_policy as tvp  # noqa: E402  (common puts pln_chat on the path)


class PageError(RuntimeError):
    """A page would state something its inputs do not support."""


# ── numbers and tables ──────────────────────────────────────────────────────────

def num(x: float, places: int = 4) -> str:
    """A figure to `places` decimals, trailing zeros dropped but never fewer than two decimals: 0.85, 0.525, 0.7277."""
    text = f"{float(x):.{places}f}"
    head, frac = text.split(".")
    frac = frac.rstrip("0").ljust(2, "0")
    return f"{head}.{frac}"


def tv(s: float, c: float, places: int = 4) -> str:
    return f"({num(s, places)}, {num(c, places)})"


def count(n: float) -> str:
    return f"{int(n):,}" if float(n) == int(n) else f"{n:,.2f}"


def table(tid: str, caption: str, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    """A numbered table. The number is how the text refers to it and how the test finds it."""
    lines = [f"**Table {tid}.** {caption}", "", "| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for row in rows:
        if len(row) != len(header):
            raise PageError(f"table {tid}: a row has {len(row)} cells for {len(header)} columns")
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return lines + [""]


def fence(lines: Sequence[str], lang: str = "") -> list[str]:
    return [f"```{lang}", *lines, "```", ""]


def atoms_block(entries: Sequence[tuple[str, Optional[str]]]) -> list[str]:
    """Stored atoms, each with the file and line it stands on."""
    out = []
    for text, where in entries:
        if where:
            out.append(f"; {where}")
        out.extend(text.split("\n"))
    return fence(out, "metta")


def code(text: str) -> str:
    return f"`{text}`"


# ── the rule sets ───────────────────────────────────────────────────────────────

def policies(constants: dict) -> list:
    """The five rule sets the pages compare, with the engine's own leak and hop discount for the first two."""
    return [tvp.get_policy("legacy", hop_discount=constants["hop_discount"]), tvp.get_policy("libpln", leak=constants["leak"]),
            tvp.get_policy("uptake_v1")] + [tvp.get_policy("beta_variance", k=float(k)) for k in K_VALUES]


def policy_name(policy: Any) -> str:
    label = policy if isinstance(policy, str) else policy.label
    for k in K_VALUES:
        if label == f"beta_variance(k={k})":
            return f"`beta_variance`, k = {k}"
    return f"`{label}`"


def valuation_cell(v: Any) -> str:
    """(s, c), or the strength range and the confidence where the rule set gives a range."""
    if v.strength_range is not None:
        return f"{num(v.strength_range[0])} to {num(v.strength_range[1])}, {num(v.confidence)}"
    return tv(v.strength, v.confidence)


def links_of(route: dict) -> list[tuple[float, float]]:
    return [(e["strength"], e["confidence"]) for e in route["evidence"]]


def ratio_strength(ratio: float, half: float) -> tuple[float, float]:
    """(x, s) of the outcome-ratio rule: x = |ln ratio|, s = x / (x + h)."""
    x = abs(math.log(ratio))
    return x, x / (x + half)


# ── a link's stored atoms ───────────────────────────────────────────────────────

def source_of(link: dict) -> Optional[dict]:
    """{"kind", "reference", "tier"} read from the link's `(EffectSource <from> <to> <kind> "<reference>" <tier>)` atom."""
    for text in link.get("source") or ():
        atom = read_atom(text)
        if atom and len(atom) == 6 and atom[0] == "EffectSource":
            return {"kind": atom[3], "reference": unquote(atom[4]), "tier": atom[5]}
    return None


def study_ids(link: dict) -> list[str]:
    """The study ids of the link's `(EvidenceId <from> <to> "<id>")` atoms, each once, in file order."""
    seen: list[str] = []
    for e in link.get("evidence_ids") or ():
        atom = read_atom(e["text"])
        if atom and len(atom) == 4 and atom[0] == "EvidenceId" and unquote(atom[3]) not in seen:
            seen.append(unquote(atom[3]))
    return seen


def link_atoms(link: dict) -> list[tuple[str, Optional[str]]]:
    out: list[tuple[str, Optional[str]]] = []
    if link.get("atom"):
        out.append((link["atom"], link.get("file")))
    out += list(zip(link.get("source") or (), link.get("source_file") or ()))
    shown: set = set()
    for e in link.get("evidence_ids") or ():
        if e["text"] not in shown:
            shown.add(e["text"])
            out.append((e["text"], e["file"]))
    return out


def pmid_of(study_id: str) -> Optional[str]:
    return study_id[5:] if study_id.startswith("PMID:") else None


# ── a study record ──────────────────────────────────────────────────────────────

DESIGNS = {"randomised_trial": "randomised trial", "mendelian_randomisation": "Mendelian randomisation study",
           "meta_analysis": "meta-analysis", "cohort": "cohort study"}
MEASURES = {"hazard_ratio": "hazard ratio", "odds_ratio": "odds ratio", "relative_risk": "relative risk",
            "risk_ratio": "risk ratio"}


def effect_text(effect: dict) -> str:
    measure, value = effect["measure"], effect["value"]
    percent = measure in ("percent_change", "relative_reduction_percent")
    unit = "%" if percent else ""
    if measure == "percent_change":
        text = f"change of {value:g}%"
    elif measure == "relative_reduction_percent":
        text = f"relative reduction of {value:g}%"
    else:
        text = f"{MEASURES.get(measure, measure.replace('_', ' '))} {value:g}"
    inside = []
    if effect.get("ci_low") is not None and effect.get("ci_high") is not None:
        level = f"{effect['ci_level']}% " if effect.get("ci_level") else ""
        inside.append(f"{level}CI {effect['ci_low']:g}{unit} to {effect['ci_high']:g}{unit}")
    if effect.get("per"):
        inside.append(f"unit: {effect['per']}")
    return text + (f" ({'; '.join(inside)})" if inside else "")


def doi_link(record: dict) -> str:
    doi = record["pubmed"]["doi"]
    return f"[doi:{doi}](https://doi.org/{doi})"


def study_name(pmid: str, record: dict) -> str:
    pub = record["pubmed"]
    name = STUDY_NAMES.get(str(pmid))
    return f"{name + ', ' if name else ''}{pub['journal']} {pub['year']}, PMID {pmid}"


def study_link(record: dict, frm: str, to: str) -> dict:
    for link in record["links"]:
        if link["from"] == frm and link["to"] == to:
            return link
    raise PageError(f"the study record of PMID {record['pmid']} does not list the link {frm} -> {to}")


def study_lines(pmid: str, record: dict, frm: str, to: str) -> list[str]:
    """The study record behind one link: design, size, effect, and the abstract's sentence that carries the effect."""
    read = record["read"]
    outcome = read["outcomes"][study_link(record, frm, to)["outcome"]]
    parts = [DESIGNS.get(read["design"]["value"], read["design"]["value"].replace("_", " "))]
    if read.get("participants"):
        parts.append(f"{count(read['participants']['value'])} participants")
    else:
        parts.append("the abstract does not state how many people this analysis covers")
    parts.append(f"{outcome['name']}: {effect_text(outcome['effect'])}")
    arms = read.get("arms") or []
    per_arm = outcome.get("per_arm") or []
    if per_arm and all("rate" in p for p in per_arm):
        rates = " and ".join(f"{p['rate']:g} ({arms[p['arm']]['label']})" for p in per_arm)
        parts.append(f"event rates {rates} {per_arm[0]['rate_unit']}")
    elif per_arm and all("events" in p for p in per_arm):
        parts.append("events " + " and ".join(
            f"{count(p['events'])}" + (f" of {count(arms[p['arm']]['n'])}" if "n" in arms[p["arm"]] else "")
            + f" ({arms[p['arm']]['label']})" for p in per_arm))
    if read.get("follow_up"):
        f = read["follow_up"]
        parts.append(f"{f.get('statistic', '') + ' ' if f.get('statistic') else ''}follow-up {f['value']:g} {f['unit']}")
    return [f"- *Study record* ({study_name(pmid, record)}; according to PubMed, {doi_link(record)}): " + "; ".join(parts) + ".",
            f"  The abstract's sentence: \"{sentence(outcome['quote'])}\""]


QUOTE_LIMIT = 260


def sentence(quote: Any) -> str:
    """The abstract's sentence that carries the figure (the last of an outcome's quotes), cut at a word boundary with an
    ellipsis when it runs on past the figure the page needs."""
    text = quote[-1] if isinstance(quote, list) else quote
    if len(text) <= QUOTE_LIMIT:
        return text
    return text[:text.rfind(" ", 0, QUOTE_LIMIT)].rstrip(",;") + " …"


# ── the recorded reasoning trace ────────────────────────────────────────────────

RULE_NAMES = {"ModusPonens": "Modus Ponens", "NegationElimination": "Negation elimination"}


def conclusion_of(trace: dict, nodes: Sequence[str]) -> dict:
    for c in trace["conclusions"]:
        if c["path"] == list(nodes):
            return c
    raise PageError(f"the recorded trace has no conclusion for the route {' -> '.join(nodes)}")


def rule_rows(conclusion: dict, labels: dict) -> list[list[str]]:
    """One row per rule application of a traced route: the premise at both levels, the implication, the conclusion."""
    rows = []
    n = 0
    for step in conclusion["steps"]:
        label = labels[f"{step['from']}>{step['to']}"]
        for rule in step["rules"]:
            n += 1
            premises = rule["premises"]
            first = premises[0]
            implication = ""
            if len(premises) == 2:
                implication = f"{label} as an implication: {tv(*premises[1]['level1'])}"
            out = rule["conclusion"]
            rows.append([n, RULE_NAMES.get(rule["rule"], rule["rule"]),
                         f"{code(first['term'])} {tv(*first['level1'])} / {tv(*first['level0'])}", implication,
                         f"{code(out['term'])} {tv(*out['level1'])} / {tv(*out['level0'])}"])
    return rows


RULE_HEADER = ["#", "Rule", "Premise: if taken / if not taken", "Implication", "Conclusion: if taken / if not taken"]


def readout_row(label: str, conclusion: dict) -> list[str]:
    r = conclusion["readout"]
    return [label, num(r["level1"]), num(r["level0"]), num(r["divisor"]), num(conclusion["strength"]),
            num(r["library_confidence"]), num(r["confidence_factor"]), num(conclusion["confidence"])]


READOUT_HEADER = ["Route", "Conclusion strength if taken", "if not taken", "Divisor 0.98^links", "Route strength",
                  "Library confidence", "Our factor 0.9^(links − 1)", "Route confidence"]


# ── the chainer's answers ───────────────────────────────────────────────────────

HOW = {"by": "its rules applied in order", "stored": "a stored fact", "merge/revision": "`merge/revision`: the conclusions are revised",
       "specializes": "`specializes`: the direct rule replaces the route",
       "conditioned": "`conditioned` on the middle statement, then `specializes` and `merge/revision`"}


def chainer_cells(answers: dict, case: str, label: str, chainer_module: Any) -> list[str]:
    """[answer at each k..., how the chainer derived it]."""
    results = [chainer_module.one(answers, k, case, label) for k in K_VALUES]
    hows = {r["how"] for r in results}
    if len(hows) != 1:
        raise PageError(f"the chainer derived {case} {label} differently at the two k: {sorted(hows)}")
    return [tv(r["strength"], r["confidence"]) for r in results] + [HOW.get(results[0]["how"], code(results[0]["how"]))]


def chainer_versions(answers: dict) -> dict:
    """{"PeTTaChainer": commit, "PeTTa": commit} from the header of the saved answers (the same at both k)."""
    found: dict[str, set] = {}
    for k in K_VALUES:
        for line in answers[k]["header"]:
            words = line.split()
            if len(words) == 2 and words[0] in ("PeTTaChainer", "PeTTa"):
                found.setdefault(words[0], set()).add(words[1])
    if set(found) != {"PeTTaChainer", "PeTTa"} or any(len(v) != 1 for v in found.values()):
        raise PageError("the saved chainer answers do not name one PeTTaChainer and one PeTTa commit")
    return {name: next(iter(v)) for name, v in found.items()}

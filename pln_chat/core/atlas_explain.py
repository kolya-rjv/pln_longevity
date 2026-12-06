"""Plain-language explanations of an atlas ranking (POST /atlas/rank, core/atlas_ranker.py).

A clinician cannot read routes, stamps and truth values. This module turns each ranked item into a short summary sentence
and two to five bullets, and each `not_scored` entry into one plain sentence. It is deterministic and adds nothing: every
sentence is built from the item's own output fields (its routes and their evidence, `human_nulls`, `dropped_routes`,
`animal_lifespan`, the protective/harmful sides, `display_name`) and the response's request-level fields (`pc_groups`,
`disease_symbol`, `relevance`: which PC row made a mechanism or biomarker relevant, which row names the disease a cause of
death). No model is called, no fact is looked up, and the score is never read back from the text.

Wording rules (docs/atlas_pln/CONTRACT.md, "Output"): a randomized design "showed"; a genetic (Mendelian randomization),
observational, animal or mechanistic source "suggests"; never "proven" or "recommended". Effect sizes are quoted only where
the evidence reference holds them (e.g. "JUPITER (PMID 18997196), a randomized trial, showed hazard ratio 0.56 (0.46-0.69)
vs placebo"). What lowered the score is always named: a human no-effect finding, a harmful finding, a dropped surrogate
route.

`explanation` = {"summary": str, "bullets": [str, ...], "sources": [{"pmid": str|None, "trial": str|None}, ...]}; `sources`
lists every study the text cites, so a reader (and the tests) can check each against the item's evidence.
"""
from __future__ import annotations

import re
from typing import Optional

MAX_BULLETS = 5
MIN_BULLETS = 2

APPROVAL_SOURCES = {"ChEMBLIndication": "ChEMBL phase-4 indication", "FDALabelIndication": "FDA label",
                    "FDALabel": "FDA label"}

#: the design token of an EffectSource reference -> (plain words, whether it is a randomized design that "showed")
DESIGNS: dict[str, tuple[str, bool]] = {
    "rct": ("randomized trial", True),
    "randomizedcontrolledtrial": ("randomized trial", True),
    "tworandomizedcontrolledtrials": ("two randomized trials", True),
    "metaanalysisofrcts": ("meta-analysis of randomized trials", True),
    "meta-analysis of rcts": ("meta-analysis of randomized trials", True),
    "mendelianrandomization": ("Mendelian randomization (genetic) study", False),
    "mendelianrandomizationmetaanalysis": ("Mendelian randomization (genetic) meta-analysis", False),
}

#: the EffectSource kind -> design, when the reference names none
SOURCE_DESIGNS: dict[str, tuple[str, bool]] = {
    "PubMedRandomizedControlledTrial": ("randomized trial", True),
    "PubMedRCT": ("randomized trial", True),
    "PubMedMetaAnalysis": ("meta-analysis of randomized trials", True),
    "PubMedObservationalCohort": ("observational cohort study", False),
    "PubMedMendelianRandomization": ("Mendelian randomization (genetic) study", False),
}

TIER_WORDS = {
    "MultipleHumanTrials": "evidence from several human trials",
    "SingleHumanTrial": "a single human trial",
    "RCT_Human": "a randomized human trial",
    "Epidemiological": "an observational study",
    "MendelianRandomization": "a genetic (Mendelian randomization) study",
}

_PLAIN = {"HbA1c": "HbA1c", "BodyMassIndex": "body mass index (BMI)", "LDLCholesterol": "LDL cholesterol",
          "Lipoproteina": "lipoprotein(a)"}
_PMID_RE = re.compile(r"^PMID:\s*(\d+)\s*$", re.I)
_RATIO_RE = re.compile(r"^(hazard ratio|relative risk reduction|relative risk|rate ratio|odds ratio|risk ratio)\b", re.I)
_WINDOW = {"EarlyWindow": "early", "LateWindow": "late", "UnspecifiedWindow": "any"}


# ── words ───────────────────────────────────────────────────────────────────────

def plain(symbol: str) -> str:
    """A KB symbol in words: Biomarker_LDLCholesterol -> "LDL cholesterol", Mech_VascularAging -> "vascular aging",
    CoronaryHeartDisease -> "coronary heart disease", Gene_HMGCR -> "HMGCR". Rendering only, no lookup."""
    s = str(symbol)
    for prefix in ("Biomarker_", "Mech_", "Pathway_", "Lifestyle_"):
        if s.startswith(prefix):
            s = s[len(prefix):]
            break
    if s.startswith("Gene_"):
        return s[5:]
    if s in _PLAIN:
        return _PLAIN[s]
    if any(ch.isdigit() for ch in s):
        return s.replace("_", " ")
    words = re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+", s.replace("_", " "))
    if not words:
        return s
    return " ".join(w if (w.isupper() and len(w) > 1) else w.lower() for w in words)


def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _num(x: Optional[float]) -> str:
    return "0" if not x else f"{x:.2f}"


def _join(parts: list[str]) -> str:
    parts = [p for p in parts if p]
    if len(parts) <= 1:
        return "".join(parts)
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def _windows(ws: list[str]) -> str:
    named = sorted({_WINDOW.get(w, w) for w in ws}, key=["early", "late", "any"].index)
    if "any" in named:
        return "a row with no window"
    return f"{' and '.join(named)} window" + ("s" if len(named) > 1 else "")


# ── one evidence reference ──────────────────────────────────────────────────────

def parse_reference(evidence: dict) -> dict:
    """{pmid, trial, design, randomized, effect} read off one evidence entry's `reference` (the KB's EffectSource text,
    "...; PMID:18997196; JUPITER; RCT; hazard ratio 0.56 (0.46-0.69) vs placebo"), falling back to the source kind for the
    design. Only what the reference holds; a missing part is None."""
    ref = str(evidence.get("reference") or "")
    segs = [s.strip() for s in ref.split(";") if s.strip()]
    pmid = None
    design_at = None
    for i, s in enumerate(segs):
        m = _PMID_RE.match(s)
        if m and pmid is None:
            pmid = m.group(1)
        if s.casefold() in DESIGNS and design_at is None:
            design_at = i
    if pmid is None:
        for sid in evidence.get("study") or ():
            m = _PMID_RE.match(str(sid))
            if m:
                pmid = m.group(1)
                break
    trial = effect = None
    if design_at is not None:
        design, randomized = DESIGNS[segs[design_at].casefold()]
        start = next((i + 1 for i, s in enumerate(segs) if _PMID_RE.match(s)), 0)
        names = [s for s in segs[start:design_at] if not s.upper().startswith(("CHEMBL", "FDA SET_ID"))]
        trial = ", ".join(names) or None
        if design_at + 1 < len(segs):
            effect = segs[design_at + 1]
    else:
        design, randomized = SOURCE_DESIGNS.get(str(evidence.get("source") or ""), (None, False))
    return {"pmid": pmid, "trial": trial, "design": design, "randomized": randomized, "effect": effect}


def _short_effect(effect: Optional[str]) -> Optional[str]:
    """An effect as the reference states it, cut at its first parenthetical aside when long (the numbers stay verbatim)."""
    if not effect:
        return None
    if len(effect) > 90 and " (" in effect and not _RATIO_RE.match(effect):
        effect = effect.split(" (", 1)[0]
    return effect


def _cite(p: dict, sources: list) -> str:
    """'JUPITER (PMID 18997196), a randomized trial' / 'PMID 12876091, a randomized trial' / 'a randomized trial'."""
    who = p["trial"]
    if p["pmid"]:
        who = f"{who} (PMID {p['pmid']})" if who else f"PMID {p['pmid']}"
    if p["pmid"] or p["trial"]:
        src = {"pmid": p["pmid"], "trial": p["trial"]}
        if src not in sources:
            sources.append(src)
    design = p["design"]
    if who and design:
        article = "" if design.startswith("two ") else ("an " if design[0] in "aeiouAEIOU" else "a ")
        return f"{who}, {article}{design}"
    if who:
        return who
    if design:
        return ("an " if design[0] in "aeiouAEIOU" else "a ") + design
    return "a study"


# ── bullets ─────────────────────────────────────────────────────────────────────

def _relevance_phrase(rows: list[dict], key: str, value: str) -> str:
    """'PC1M lists hypercholesterolemia (early and late windows)' for the rows that made `value` relevant."""
    by: dict[tuple[str, str], list[str]] = {}
    for r in rows:
        if r.get(key) == value:
            what = r.get("condition", value)
            by.setdefault((r["pc_group"], what), []).append(r["window"])
    parts = []
    for (group, what), ws in by.items():
        kind = " as a mechanism" if what.startswith("Mech_") else ""
        parts.append(f"{group} lists {plain(what)}{kind} ({_windows(ws)})")
    return "; ".join(parts)


def _direct_bullet(route: dict, name: str, sources: list) -> str:
    ev = route["evidence"][0] if route.get("evidence") else {}
    p = parse_reference(ev)
    target = plain(route["nodes"][-1])
    harm = route["sign"] == "Pos"
    effect = _short_effect(p["effect"])
    if ev.get("source") in APPROVAL_SOURCES and not harm:
        label = APPROVAL_SOURCES[ev["source"]]
        if p["trial"] or p["pmid"]:
            verb = "showed" if p["randomized"] else "suggests"
            what = effect or f"a lower risk of {target}"
            return f"Approved for {target} ({label}). Its outcome evidence: {_cite(p, sources)}, {verb} {what}."
        return (f"Approved for {target} ({label}). The knowledge base holds no outcome-trial ratio for it, so this link "
                f"is scored at the default strength {ev.get('strength', route['strength']):.2f}.")
    direction = f"a higher risk of {target}" if harm else f"a lower risk of {target}"
    cite = _cite(p, sources)
    sep = "," if ", " in cite else ""
    if p["randomized"]:
        text = f"{cite[0].upper() + cite[1:]}{sep} showed {effect or direction}"
        if not effect:
            text += " (the knowledge base holds the direction, not the size of the effect)"
    else:
        text = f"{cite[0].upper() + cite[1:]}: evidence suggests {effect or direction}"
        if ev.get("tier") == "Epidemiological":
            text += "; an association, not a randomized trial, so it carries less weight"
    text += "."
    if harm:
        text = "Harmful finding: " + text + " This is subtracted from the score."
    return text


def _chain_bullet(route: dict, name: str, relevance: dict, sources: list, others: list[dict]) -> str:
    """A route through a relevant biomarker or mechanism."""
    nodes = route["nodes"]
    target = plain(nodes[-1])
    evs = route.get("evidence") or []
    if route["kind"] == "biomarker":
        marker = next((n for n in nodes[1:-1] if n.startswith("Biomarker_")), nodes[1])
        first = next((e for e in evs if e.get("to") == marker), evs[0] if evs else {})
        last = next((e for e in evs if e.get("from") == marker), evs[-1] if evs else {})
        p1, p2 = parse_reference(first), parse_reference(last)
        eff = _short_effect(p1["effect"])
        verb = "showed" if p1["randomized"] else "suggests"
        c1 = _cite(p1, sources)
        c1 += "," if ", " in c1 else ""
        # the two links' own signs (2026-12-06): a drug may RAISE a protective marker (bone mineral density), and a higher
        # marker may LOWER the disease; a missing sign reads as the cardiovascular layer's (the drug lowers, higher raises)
        moves = "raises" if first.get("sign") == "Pos" else "lowers"
        effect_of_higher = "lowers" if last.get("sign") == "Neg" else "raises"
        head = (f"Through {plain(marker)}: {c1} {verb} {eff}" if eff else
                f"Through {plain(marker)}: {c1} {verb} {name} {moves} {plain(marker)}")
        c2 = _cite(p2, sources)
        c2 += "," if ", " in c2 else ""
        mid = f"; {c2} suggests that higher {plain(marker)} {effect_of_higher} the risk of {target}"
        why = _relevance_phrase(relevance.get("biomarkers", []), "biomarker", marker)
        text = head + mid + "." + (f" It counts because {why}." if why else "")
    else:
        mechs = [n for n in nodes[1:-1] if n.startswith("Mech_")]
        chain = " -> ".join([name] + [plain(n) for n in nodes[1:]])
        cited = [_cite(parse_reference(e), sources) for e in evs if parse_reference(e)["pmid"]]
        text = f"Through {_join([plain(m) for m in mechs]) or 'a mechanism'}: evidence suggests the chain {chain}"
        if cited:
            text += f" ({'; '.join(cited)})"
        text += "."
        why = "; ".join(filter(None, (_relevance_phrase(relevance.get("mechanisms", []), "mechanism", m) for m in mechs)))
        if why:
            text += f" It counts because {why}."
    if route["sign"] == "Pos":
        text = "Harmful finding: " + text + " This is subtracted from the score."
    if not route.get("combined", True):
        text += " " + _not_combined(route, others, sources)
    return text


def _not_combined(route: dict, others: list[dict], sources: list) -> str:
    """Why a route was not revised in: the study (or link) it shares with a stronger route of the same sign, by name."""
    mine = set(route.get("units") or ())
    for o in others:
        if o is route or o["sign"] != route["sign"] or not (mine & set(o.get("units") or ())):
            continue
        studies = {sid for e in route.get("evidence", ()) for sid in (e.get("study") or ())}
        for e in o.get("evidence", ()):
            if studies & set(e.get("study") or ()):
                p = parse_reference(e)
                if p["trial"] or p["pmid"]:
                    who = f"{p['trial']}, PMID {p['pmid']}" if p["trial"] and p["pmid"] else (p["trial"] or f"PMID {p['pmid']}")
                    _cite(p, sources)
                    return f"Not counted twice: it rests on the same study ({who}) as a stronger route."
        return "Not counted twice: it shares a link with a stronger route."
    return "Not added as separate evidence: it shares a study or a link with a stronger route."


def _null_bullet(null: dict, protective: Optional[dict], sources: list) -> str:
    src = {"pmid": null["pmid"], "trial": None}
    if src not in sources:
        sources.append(src)
    what = (f"PMID {null['pmid']} ({TIER_WORDS.get(null['tier'], null['tier'])}) found no effect on "
            f"{plain(null['disease'])}")
    if null.get("applied") and protective:
        before = protective.get("supportive_value", protective["value"])
        return (f"No-effect finding lowered the score: {what}; it took the protective value from {_num(before)} to "
                f"{_num(protective['value'])}.")
    return f"{what[0].upper() + what[1:]}, but it was not counted against the protective evidence: {null.get('reason')}."


def _dropped_bullet(d: dict, name: str, sources: list) -> str:
    src = {"pmid": d["null"], "trial": None}
    if src not in sources:
        sources.append(src)
    chain = " -> ".join([name] + [plain(n) for n in d["nodes"][1:]])
    return (f"Dropped route: the indirect argument {chain} was not counted, because it rests on the study of PMID "
            f"{d['null']}, which measured the outcome itself and found no effect.")


def _animal_bullet(item: dict, disease: str, relevance: dict) -> str:
    a = item["animal_lifespan"]
    tiers = {e.get("tier") for r in a.get("routes", ()) for e in r.get("evidence", ()) if e.get("kind") == "translation"}
    n_papers, n_rows = len(a.get("papers") or ()), a.get("rows", 0)
    found = f"DrugAge, {n_rows} result{'s' if n_rows != 1 else ''} from {n_papers} paper{'s' if n_papers != 1 else ''}"
    if a.get("protective") and a.get("harmful"):
        direction = "mixed: some suggest a longer lifespan, some a shorter one"
    elif a.get("harmful"):
        direction = "evidence suggests a shorter lifespan"
    else:
        direction = "evidence suggests a longer lifespan"
    text = f"Animal lifespan studies ({found}): {direction}."
    if "AnimalStudies_Replicated" in tiers:
        text += " At least one is in a vertebrate, so it is carried to humans at the replicated-animal tier."
    elif "AnimalStudies_Single" in tiers:
        text += " None is in a vertebrate, so it is carried to humans at the weaker single-animal tier."
    if a.get("in_score"):
        rows = relevance.get("cause_of_death", [])
        groups = sorted({r["pc_group"] for r in rows})
        why = (f"{_join(groups)} list{'s' if len(groups) == 1 else ''} {plain(disease)} as a cause of death" if groups
               else "the disease is a cause of death in a requested PC row")
        text += f" It counts toward the score only through mortality, because {why}."
        harmful = item.get("harmful") or {}
        if a.get("harmful") and ANIMAL_NODE in (harmful.get("best_route") or {}).get("nodes", ()):
            text += f" The shorter-lifespan results are the harmful side ({_num(harmful.get('value'))}), subtracted from the score."
    else:
        text += f" It is reported only and does not count: the selected PC group(s) do not list {plain(disease)} as a cause of death."
    return text


ANIMAL_NODE = "AnimalLifespan"


def _basis(item: dict, name: str) -> str:
    """What the protective side rests on, in words, from its read-out best route."""
    prot = item.get("protective")
    if not prot:
        return "it has no protective evidence that counts"
    nodes = (prot.get("best_route") or {}).get("nodes") or []
    route = next((r for r in item["routes"] if r["nodes"] == nodes and r["sign"] == "Neg"), None)
    if ANIMAL_NODE in nodes:
        return "the score rests on animal lifespan studies only, with no counted human outcome evidence"
    if route is None:
        return "the score rests on its strongest protective route"
    if route["kind"] == "direct":
        ev = route["evidence"][0] if route.get("evidence") else {}
        p = parse_reference(ev)
        if ev.get("source") in APPROVAL_SOURCES:
            return (f"the score rests mainly on its approved indication and the outcome trial {p['trial']}" if p["trial"] else
                    "the score rests mainly on its approved indication (no outcome-trial ratio held, so a default strength)")
        if ev.get("tier") == "Epidemiological":
            return "the score rests mainly on observational human studies"
        return "the score rests mainly on a human outcome trial"
    if route["kind"] == "biomarker":
        marker = next((n for n in nodes[1:-1] if n.startswith("Biomarker_")), "")
        return f"the score rests mainly on its effect on {plain(marker)}, a cause of the disease in genetic studies"
    return "the score rests mainly on a mechanistic route"


def _safety_findings(entry: dict) -> list[dict]:
    """The patient-safety findings that count (not superseded by a lab value), strongest first (core/atlas_safety.py)."""
    return [f for f in entry.get("safety") or () if not f.get("superseded")]


def _safety_bullet(item: dict, name: str) -> list[str]:
    """One bullet naming every safety finding of the item for this patient: what, with which patient fact, from which
    source, the label sentence of the strongest, and how it entered the score (the harmful side)."""
    found = _safety_findings(item)
    superseded = [f for f in item.get("safety") or () if f.get("superseded")]
    if not found and not superseded:
        return []
    parts = [f.get("finding") or f"{f['severity']} ({f.get('trigger_name') or f['trigger']})" for f in found[:2]]
    if len(found) > 2:
        parts.append(f"and {len(found) - 2} more (see `safety`)")
    if not found:
        text = (f"For this patient, a label limit on {name} was checked against the patient's own value and does not "
                f"apply: {superseded[0]['superseded']}.")
        return [text]
    head = "Blocked for this patient" if item.get("blocked") else "For this patient"
    text = f"{head}: {'; '.join(parts)}."
    quote = (((found[0].get("detail") or {}).get("label") or {}).get("quote") or "").strip()
    if quote:
        text += f' The label says: "{quote[:220]}{"..." if len(quote) > 220 else ""}".'
    harm = (item.get("harmful") or {}).get("value")
    if harm is not None:
        text += (f" Each finding is harmful evidence from the label's severity (atlas-safety-tier); with any other harmful "
                 f"route it gives the harmful side {_num(harm)}.")
    return [text]


def explain_item(item: dict, context: dict) -> dict:
    """The explanation of one ranked item (see the module docstring). `context`: the response's `disease_symbol`,
    `pc_groups` and `relevance`."""
    name = item.get("display_name") or item["name"]
    disease = context.get("disease_symbol") or "the disease"
    relevance = context.get("relevance") or {}
    sources: list[dict] = []

    direct = [r for r in item["routes"] if r["kind"] == "direct"]
    chains = [r for r in item["routes"] if r["kind"] in ("biomarker", "mechanistic")]
    direct_b = [_direct_bullet(r, name, sources) for r in direct]
    chain_b = [_chain_bullet(r, name, relevance, sources, item["routes"]) for r in chains]
    lower_b = ([_null_bullet(n, item.get("protective"), sources) for n in item.get("human_nulls", ())]
               + [_dropped_bullet(d, name, sources) for d in item.get("dropped_routes", ())])
    animal_b = [_animal_bullet(item, disease, relevance)] if item.get("animal_lifespan") else []
    extra_b: list[str] = []
    if item.get("origin") == "on_the_fly":
        extra_b.append(f"{name} is not in the curated knowledge base: its evidence was built at request time from ChEMBL, "
                       f"NLM MED-RT, the FDA label and DrugAge by the same rules, and has not been hand-reviewed.")
    if not direct and not item.get("human_nulls"):
        extra_b.append(f"The knowledge base holds no human outcome study of {name} for {plain(disease)}.")
    if item.get("complete") is False:
        extra_b.append("The engine did not finish deriving every route; the score uses the routes it found.")

    if len(direct_b) + len(chain_b) + len(lower_b) + len(animal_b) + len(extra_b) < MIN_BULLETS:
        missing = []
        if not item.get("animal_lifespan"):
            missing.append("no animal lifespan data (DrugAge)")
        if not chains:
            pcs = context.get("pc_groups") or ()
            missing.append(f"no counted route through a biomarker or mechanism that {_join(list(pcs)) or 'the PC groups'} "
                           f"list{'s' if len(pcs) == 1 else ''}")
        if missing:
            extra_b.append(f"Nothing else counts: the knowledge base holds {_join(missing)} for {name}.")

    safety_b = _safety_bullet(item, name)
    groups = [safety_b, direct_b, chain_b, lower_b, animal_b, extra_b]

    def total() -> int:
        return sum(len(g) for g in groups)

    # at most five bullets: merge the least specific groups first, never drop what lowered the score (the safety bullet is
    # one bullet and comes first)
    for i in (2, 1, 3, 5):
        if total() <= MAX_BULLETS:
            break
        if len(groups[i]) > 1:
            groups[i] = [" ".join(groups[i])]
    bullets = [b for g in groups for b in g][:MAX_BULLETS]

    section = "treatments" if item.get("section") == "treatment" else "investigational options"
    lowered = []
    if any(n.get("applied") for n in item.get("human_nulls", ())):
        lowered.append("a human no-effect finding")
    if item.get("dropped_routes"):
        lowered.append("a dropped surrogate route")
    if item.get("harmful"):
        if _safety_findings(item):
            lowered.append(f"safety findings for this patient (harmful {_num(item['harmful'].get('value'))})")
        else:
            lowered.append(f"harmful findings ({_num(item['harmful'].get('value'))})")
    prot_v = (item.get("protective") or {}).get("value")
    if item.get("section") == "blocked":
        first = _safety_findings(item)[0] if _safety_findings(item) else {}
        would = "treatments" if item.get("section_if_not_blocked") == "treatment" else "investigational options"
        summary = (f"{name} is blocked for this patient and listed apart from the ranking: "
                   f"{first.get('finding') or 'a contraindication'}. Among {would} it scores {item['score']:.2f} "
                   f"(protective {_num(prot_v)} minus harmful {_num((item.get('harmful') or {}).get('value'))}); "
                   f"{_basis(item, name)}.")
        return {"summary": summary, "bullets": bullets, "sources": sources}
    summary = (f"{name} ranks {_ordinal(int(item.get('section_rank') or item.get('rank') or 0))} among {section} "
               f"(score {item['score']:.2f} = protective {_num(prot_v)} minus harmful "
               f"{_num((item.get('harmful') or {}).get('value'))}); {_basis(item, name)}")
    summary += (f", lowered by {_join(lowered)}." if lowered else ".")
    return {"summary": summary, "bullets": bullets, "sources": sources}


# ── not scored ──────────────────────────────────────────────────────────────────

def explain_not_scored(entry: dict, context: dict) -> str:
    """One plain sentence for a `not_scored` entry, read off the ranker's own reason (a fixed set of phrasings it writes)."""
    name = entry.get("display_name") or entry["name"]
    reason = str(entry.get("reason") or "")
    disease = plain(context.get("disease_symbol") or "the disease")
    pcs = list(context.get("pc_groups") or ())
    groups = _join(pcs) or "the selected PC groups"
    do, lists = ("does", "lists") if len(pcs) == 1 else ("do", "list")
    if reason.startswith("not in the candidate pool"):
        return f"{name} is not ranked: it is not among the candidates the knowledge base lists for {disease}."
    if reason.startswith("no Effect link and no DrugAge row"):
        return f"{name} is not ranked: the knowledge base holds no study link and no animal lifespan data for it."
    if reason.startswith(("derivation refused by the planner", "derivation did not finish", "the read-out did not finish")):
        return (f"{name} is not ranked: the reasoning engine could not finish evaluating it within its limits. This is a "
                f"technical limit, not a judgement about the drug.")
    if reason.startswith("its only counted route(s) were dropped"):
        nulls = sorted({d.get("null") for d in entry.get("dropped_routes") or () if d.get("null")})
        studies = _join([f"PMID {n}" for n in nulls]) or "a human outcome study"
        return (f"{name} is not ranked: its only supporting argument was indirect (through a biomarker) and rests on "
                f"{studies}, which measured the outcome itself and found no effect.")
    if reason.startswith("only animal lifespan evidence"):
        return (f"{name} is not ranked: it has only animal lifespan evidence, which counts only when {groups} {lists} "
                f"{disease} as a cause of death, and {'it does' if len(pcs) == 1 else 'they do'} not.")
    if "not relevant to" in reason:
        m = re.search(r"\(([^()]*)\)\s*$", reason)
        through = _join([plain(s.strip()) for s in m.group(1).split(",")]) if m else "mechanisms or biomarkers"
        text = (f"{name} is not ranked: its evidence reaches {disease} only through {through}, which {groups} "
                f"{do} not list.")
        if "animal lifespan evidence does not enter the score" in reason:
            text += f" Its animal lifespan evidence does not count either: {groups} {do} not list {disease} as a cause of death."
        return text
    if reason.startswith("no route from it reaches") or reason.startswith("no derived route"):
        text = f"{name} is not ranked: none of its evidence in the knowledge base links it to {disease} or a subtype."
        nulls = [n.get("pmid") for n in entry.get("human_nulls") or () if n.get("pmid")]
        if nulls:
            text += (f" A human outcome study ({_join([f'PMID {n}' for n in nulls])}) found no effect on {disease}, and "
                     f"nothing supports it.")
        return text
    return f"{name} is not ranked: {reason}."


def explain_ranking(result: dict) -> dict:
    """Add `explanation` to every item (ranked or blocked) and every `not_scored` entry of a ranking (in place; returns
    it)."""
    context = {"disease_symbol": result.get("disease_symbol"), "pc_groups": result.get("pc_groups"),
               "relevance": result.get("relevance") or {}}
    for item in list(result.get("items", ())) + list(result.get("blocked") or ()):
        item["explanation"] = explain_item(item, context)
    for entry in result.get("not_scored", ()):
        entry["explanation"] = explain_not_scored(entry, context)
        found = _safety_findings(entry)
        if found:
            entry["explanation"] += (" For this patient it would also be "
                                     + "; ".join(f.get("finding") or f["severity"] for f in found[:2]) + ".")
    return result


def render_markdown(explanation: dict) -> str:
    """The explanation as Markdown (the UI's expandable view)."""
    return explanation["summary"] + "\n\n" + "\n".join(f"- {b}" for b in explanation["bullets"])


__all__ = ["explain_item", "explain_not_scored", "explain_ranking", "parse_reference", "plain", "render_markdown"]

"""Per-candidate baseline features and the plain, arm-neutral evidence text shown to clinicians.

Every candidate in the ranker's pool (items + not_scored) gets the same treatment: the features are
read from the ranker's output item (when it has one) and from the KB index, never from the item's
rank or score. The display text is built only from these features, so an item reads the same
whichever list it appears in and whether or not the ranker scored it.

Which diseases count is the ranker's `disease_targets` (fallback: the KB's Inheritance closure of the
risk area, the ranker's own rule). Human evidence is read by sign: benefit (counts for the baseline as
a human paper), no benefit (ReportedNull) and harm (a Pos compound -> disease link, a ReportedHarm
record, or the ranker's sign-aware kinds `human_harm` / `human_cohort_harm`). Harm never counts for
the baseline, as paper_check counts benefit only, but it is always shown in the packet.

The display text names the risk area: `area` is the area in plain words inside a sentence ("stroke",
"chronic kidney disease"). None is cardiovascular disease, the first area the harness covered, whose
wording is kept as it was.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .baseline import BaselineFeatures, lifespan_findings, lifespan_phrase
from .common import CVD_ROOT, strip_prefix
from .kb import HARM_RESULTS, NULL_RESULTS, KBIndex, itp_validated

HUMAN_TRIAL_TIERS = {"RCT_Human", "MultipleHumanTrials", "SingleHumanTrial", "MetaAnalysis_Human"}
OBSERVATIONAL_TIERS = {"Epidemiological"}
# The ranker's evidence_kinds, old and sign-aware: what each says about the candidate.
HARM_KINDS = {"human_harm": "trial", "human_cohort_harm": "cohort"}
KNOWN_KINDS = {"approved", "human_trial", "human_harm", "human_cohort", "human_cohort_harm", "drugage",
               "mechanistic", "mechanistic_harm", "active_trial"}
LABEL_SOURCE = re.compile(r"label|fda|approv", re.I)
TRIAL_SOURCE = re.compile(r"clinicaltrials|nct", re.I)
PMID = re.compile(r"(?:PMID[:\s]*)?\b(\d{6,9})\b")
WINDOW_SYMBOL = {"early": "EarlyWindow", "late": "LateWindow"}


def disease_phrase(area: str | None) -> str:
    """The risk area as the display text writes it: 'cardiovascular disease' when no area is given."""
    return area or "cardiovascular disease"


def outcomes_phrase(area: str | None) -> str:
    return f"{area} outcomes" if area else "cardiovascular outcomes"


def humanize(symbol: str) -> str:
    """'MTORSignaling' -> 'MTOR signaling', 'CholesterolBiosynthesis' -> 'cholesterol biosynthesis'."""
    words = re.findall(r"[A-Z][A-Z0-9]*(?=[A-Z][a-z])|[A-Z]?[a-z0-9]+|[A-Z][A-Z0-9]*", symbol.replace("_", " "))
    return " ".join(w if w.isupper() and len(w) > 1 else w.lower() for w in words)


def is_human_trial_tier(tier: str | None) -> bool:
    t = str(tier or "")
    return t in HUMAN_TRIAL_TIERS or ("Human" in t and "Animal" not in t and t != "Epidemiological")


def is_observational_tier(tier: str | None) -> bool:
    return str(tier or "") in OBSERVATIONAL_TIERS


def _pmid(reference: str) -> str:
    m = PMID.search(reference or "")
    return m.group(1) if m else ""


def disease_targets(output: dict | None, kb: KBIndex) -> list[str]:
    """The diseases whose evidence counts: the ranker's own list when its output has one."""
    got = (output or {}).get("disease_targets")
    if isinstance(got, list) and got:
        return [str(x) for x in got]
    return kb.disease_targets((output or {}).get("disease_symbol") or CVD_ROOT)


def side_truth(side) -> dict | None:
    """A ranker side (protective / harmful) read defensively: its own strength / confidence, else those of a
    nested conclusion ("revised", "conclusion", "combined"); every other field is kept as given. The
    harness never orders by these; they are recorded in results.json."""
    if not isinstance(side, dict):
        return None
    out = {k: side.get(k) for k in ("strength", "confidence") if isinstance(side.get(k), (int, float))}
    if len(out) < 2:
        for key in ("revised", "conclusion", "combined"):
            sub = side.get(key)
            if isinstance(sub, dict) and all(isinstance(sub.get(k), (int, float)) for k in ("strength", "confidence")):
                out = {"strength": sub["strength"], "confidence": sub["confidence"]}
                break
    extra = sorted(k for k in side if k not in ("strength", "confidence"))
    return {**out, **({"other_fields": extra} if extra else {})} or None


def _ref(rec: dict) -> str:
    return f"PMID {rec['pmid']}" if rec.get("pmid") else (rec.get("reference") or "")


@dataclass
class Candidate:
    """A pool member with its baseline features and display facts."""
    name: str
    item: dict | None
    features: BaselineFeatures
    human_nulls: list = field(default_factory=list)
    targets: list = field(default_factory=list)       # [(gene, sign)]
    drugage_pmids: list = field(default_factory=list)  # distinct PMIDs over all DrugAge rows
    not_scored_reason: str | None = None
    human_harms: list = field(default_factory=list)   # [{design: trial|cohort, outcome, pmid, reference}]
    human_cohorts: list = field(default_factory=list)  # observational benefit [{outcome, pmid, reference}]
    mechanistic_harm: bool = False                    # the ranker's kind mechanistic_harm
    area: str | None = None                           # the risk area in plain words; None = cardiovascular disease

    @property
    def human(self) -> bool:
        return self.features.approved or bool(self.features.human_papers)

    @property
    def null_only(self) -> bool:
        return bool(self.human_nulls) and not self.human

    @property
    def animal_only(self) -> bool:
        """DrugAge evidence and no human evidence of benefit. A human cohort showing benefit is human
        evidence, so an item with a cohort and DrugAge rows is not animal-only, even though the atlas v2
        key's human_papers flag (trials only) does not count it."""
        return not self.human and not self.human_cohorts and bool(self.drugage_pmids)

    @property
    def any_human(self) -> bool:
        """Any human evidence at all, whatever its sign (benefit, null, harm, observational)."""
        return self.human or bool(self.human_nulls or self.human_harms or self.human_cohorts)

    def kinds(self) -> list[str]:
        """Arm-neutral evidence kinds for the packet."""
        out = []
        if self.features.approved:
            out.append(f"FDA-approved for {disease_phrase(self.area)}")
        if self.features.human_papers:
            out.append("Human trial")
        if self.human_nulls:
            out.append("Human trial without benefit")
        if any(h["design"] == "trial" for h in self.human_harms):
            out.append("Human trial reporting harm")
        if self.human_cohorts:
            out.append("Human observational study")
        if any(h["design"] == "cohort" for h in self.human_harms):
            out.append("Human observational study reporting harm")
        if self.drugage_pmids:
            out.append("Animal lifespan (DrugAge)")
        if self.targets:
            out.append("Mechanism")
        if self.mechanistic_harm:
            out.append("Mechanism pointing to harm")
        return out

    def evidence_text(self) -> str:
        f = self.features
        parts = []
        if f.approved:
            parts.append(f"FDA-labelled for {disease_phrase(self.area)}.")
        for p in f.human_papers[:2]:
            year = f" ({p['year']})" if p.get("year") else ""
            ref = f": PMID {p['pmid']}" if p.get("pmid") else (f": {p['reference']}" if p.get("reference") else "")
            parts.append(f"Human trial{year} reporting benefit{ref}.")
        for n in self.human_nulls[:2]:
            ref = f" (PMID {n['pmid']})" if n.get("pmid") else ""
            parts.append(f"Human trial reported no benefit for {outcomes_phrase(self.area)}{ref}.")
        for h in self.human_harms[:2]:
            what = "Human trial / meta-analysis" if h["design"] == "trial" else "Human observational study"
            ref = f" ({_ref(h)})" if _ref(h) else ""
            parts.append(f"{what} reported harm on {h['outcome']}{ref}.")
        for c in self.human_cohorts[:2]:
            ref = f" ({_ref(c)})" if _ref(c) else ""
            parts.append(f"Human observational study reporting benefit on {c['outcome']}{ref}.")
        if f.drugage:
            only = "" if self.any_human else (f" Animal studies only; not tested for {disease_phrase(self.area)} "
                                              "in people.")
            parts.append(f"{lifespan_phrase(f.drugage)}.{only}")
        elif self.drugage_pmids:
            parts.append(f"Animal lifespan data in DrugAge ({len(self.drugage_pmids)} "
                         f"paper{'s' if len(self.drugage_pmids) != 1 else ''}) without a consistent gain.")
        if self.targets:
            acts = ", ".join(f"{'lowers' if s == 'Neg' else 'raises'} {strip_prefix(g)}" for g, s in self.targets[:4])
            parts.append(f"Mechanism: {acts}.")
        if self.mechanistic_harm:
            parts.append(f"A mechanistic chain points to harm for {disease_phrase(self.area)}.")
        if f.pathway_hits:
            parts.append("Pathways: " + ", ".join(humanize(strip_prefix(p)) for p in f.pathway_hits[:4]) + ".")
        return " ".join(parts) or "No evidence recorded."


def relevant_mechanisms(request: dict, output: dict | None, kb: KBIndex) -> list[str]:
    if output and output.get("relevant_mechanisms") is not None:
        return list(output["relevant_mechanisms"])
    window = request.get("risk_window")
    windows = [WINDOW_SYMBOL[window]] if window in WINDOW_SYMBOL else list(WINDOW_SYMBOL.values())
    out: list[str] = []
    for pc in request.get("pc_groups", []):
        for w in windows:
            out += [m for m in kb.pc_mechanism.get((pc, w), []) if m not in out]
    return out


def _route_evidence(item: dict | None):
    for route in (item or {}).get("routes", []) or []:
        for ev in route.get("evidence", []) or []:
            yield route, ev


def _effect_sign(kb: KBIndex, name: str, ev: dict, route: dict) -> str | None:
    """The sign of the link an evidence entry stands for: the entry's own `sign`, else the KB Effect
    whose paired source has the same reference, else (direct route) the route's sign."""
    if ev.get("sign") in ("Pos", "Neg"):
        return ev["sign"]
    sign = next((e.sign for e in kb.effects if e.src == name and e.dst == ev.get("to")
                 and any(src["reference"] == str(ev.get("reference")) for src in e.sources)), None)
    if sign is None and len(route.get("nodes") or []) == 2:
        sign = route.get("sign")
    return sign


def build_candidate(name: str, item: dict | None, output: dict | None, kb: KBIndex, request: dict,
                    not_scored_reason: str | None = None, targets: list[str] | None = None,
                    area: str | None = None) -> Candidate:
    """`area`: the risk area in plain words for the display text (None = cardiovascular disease)."""
    kinds = set((item or {}).get("evidence_kinds") or [])
    prov: dict[str, str] = {}
    dtargets = set(targets if targets is not None else disease_targets(output, kb))

    def outcome(sym: str) -> str:
        return humanize(sym) if sym else outcomes_phrase(area)

    # approved (atlas_v2.py:429-431)
    approved = bool((item or {}).get("approved")) or "approved" in kinds or kb.is_approved_for(name, dtargets)
    prov["approved"] = "ranker item" if (item or {}).get("approved") or "approved" in kinds else (
        "KB Approved fact" if approved else "none")

    # human papers with benefit (atlas_v2.py:432-433, paper_check.py:69-94)
    papers: dict[str, dict] = {}

    def add_paper(ref: str, year, source: str):
        pmid = _pmid(ref)
        key = pmid or ref
        y = year or (kb.pmid_year.get(pmid) if pmid else None)
        old = papers.get(key)
        if old is None or (y or 0) > (old.get("year") or 0):
            papers[key] = {"pmid": pmid, "reference": ref, "year": int(y) if y else None, "source": source}

    harms: dict[str, dict] = {}
    cohorts: dict[str, dict] = {}

    def add_signed(store: dict, design: str | None, to: str, ref: str):
        pmid = _pmid(ref)
        rec = {"outcome": outcome(to), "pmid": pmid, "reference": "" if pmid else ref}
        if design:
            rec["design"] = design
        store.setdefault(pmid or ref or to, rec)

    for route, ev in _route_evidence(item):
        to = str(ev.get("to", ""))
        if ev.get("from") != name or not (to in dtargets or to == (route.get("nodes") or [None])[-1]):
            continue
        if LABEL_SOURCE.search(str(ev.get("source", ""))):
            continue
        result = str(ev.get("result", "")).lower()
        if result in NULL_RESULTS:
            continue
        trial, cohort = is_human_trial_tier(ev.get("tier")), is_observational_tier(ev.get("tier"))
        if not (trial or cohort):
            continue
        sign = "Pos" if result in HARM_RESULTS else _effect_sign(kb, name, ev, route)
        ref = str(ev.get("reference") or "")
        if sign == "Pos":
            add_signed(harms, "trial" if trial else "cohort", to, ref)
        elif sign == "Neg" and trial:
            add_paper(ref, ev.get("year"), "ranker route")
        elif sign == "Neg":
            add_signed(cohorts, None, to, ref)
    for e in kb.effects:
        if e.src != name or e.dst not in dtargets:
            continue
        for src in e.sources:
            if LABEL_SOURCE.search(src["source"]):
                continue
            trial, cohort = is_human_trial_tier(src["tier"]), is_observational_tier(src["tier"])
            if e.sign == "Neg" and trial:
                add_paper(src["reference"], None, src["file"])
            elif e.sign == "Neg" and cohort:
                add_signed(cohorts, None, e.dst, src["reference"])
            elif e.sign == "Pos" and (trial or cohort):
                add_signed(harms, "trial" if trial else "cohort", e.dst, src["reference"])
    for rec in kb.human_records_for(name, dtargets):
        ref = f"PMID:{rec['pmid']}" if rec.get("pmid") else rec["id"]
        if rec.get("result") == "ReportedBenefit":
            add_paper(ref, rec.get("year"), rec["file"])
        elif str(rec.get("result", "")).lower() in HARM_RESULTS:
            add_signed(harms, "trial", rec["outcome"], ref)
    # The ranker's sign-aware kinds, when nothing above already names that harm.
    for kind, design in HARM_KINDS.items():
        if kind in kinds and not any(h["design"] == design for h in harms.values()):
            harms[kind] = {"design": design, "outcome": outcomes_phrase(area), "pmid": "", "reference": ""}
    if "human_cohort" in kinds and not cohorts:
        cohorts["human_cohort"] = {"outcome": outcomes_phrase(area), "pmid": "", "reference": ""}
    human_papers = sorted(papers.values(), key=lambda p: p.get("year") or 0, reverse=True)

    nulls = [{"pmid": r.get("pmid"), "id": r["id"]} for r in kb.human_records_for(name, dtargets)
             if r.get("result") == "ReportedNull"]
    # A snapshot record that names its outcome counts only for this risk area's diseases.
    nulls += [{"pmid": n.get("pmid")} for n in kb.human_nulls.get(name, [])
              if not n.get("outcome") or n.get("outcome") in dtargets]
    for _route, ev in _route_evidence(item):
        if ev.get("from") == name and str(ev.get("result", "")).lower() in NULL_RESULTS:
            nulls.append({"pmid": _pmid(str(ev.get("reference", "")))})
    # The KB's own null facts, (HumanNull <compound> <disease> "<pmid>" <tier>), and the nulls the ranker
    # reports on the item (item["human_nulls"]), for this risk area's diseases; a paper already listed
    # above is not listed again.
    known = {str(n.get("pmid") or "") for n in nulls}
    stated = [(n["disease"], n["pmid"]) for n in kb.null_facts.get(name, [])]
    stated += [(n.get("disease"), str(n.get("pmid") or "")) for n in (item or {}).get("human_nulls") or []
               if isinstance(n, dict)]
    for disease, pmid in stated:
        if (not disease or disease in dtargets) and pmid not in known:
            nulls.append({"pmid": pmid})
            known.add(pmid)

    # DrugAge (atlas_v2.py:320-346), rows from the file the ranker read (kb.use_ranker_drugage)
    rows = kb.drugage_rows(name)
    findings = lifespan_findings(rows, itp_validated(rows))
    if not rows and isinstance((item or {}).get("animal_lifespan"), dict):
        alt = item["animal_lifespan"].get("findings")
        if isinstance(alt, list) and all(isinstance(x, dict) and "tier" in x for x in alt):
            findings = alt
            prov["drugage"] = "ranker animal_lifespan.findings"
    prov.setdefault("drugage", f"DrugAge rows of {Path(kb.drugage_source).name}" if rows and kb.drugage_source
                    else "none")
    drugage_pmids = sorted({r.get("pubmed_id") for r in rows if r.get("pubmed_id")})

    # active trial (atlas_v2.py:466-467)
    trial = "active_trial" in kinds or any(TRIAL_SOURCE.search(str(ev.get("source", "")))
                                           for _r, ev in _route_evidence(item))

    # pathway hits and aging targets (atlas_v2.py:434, 438)
    mechs = relevant_mechanisms(request, output, kb)
    risk_pathways = set().union(*(kb.mechanism_pathway.get(m, set()) for m in mechs)) if mechs else set()
    targets = kb.targets(name)
    for _r, ev in _route_evidence(item):
        if ev.get("from") == name and str(ev.get("to", "")).startswith("Gene_"):
            targets.add(ev["to"])
    hits: dict[str, set] = {}
    for p in sorted(risk_pathways):
        overlap = targets & kb.gene_in_pathway.get(p, set())
        if overlap:
            hits[p] = overlap
    for route in (item or {}).get("routes", []) or []:
        nodes = route.get("nodes") or []
        for i, n in enumerate(nodes):
            if str(n).startswith("Pathway_"):
                genes = {g for g in nodes[:i] if str(g).startswith("Gene_")}
                hits.setdefault(n, set()).update(genes)
    aging = sorted({g for genes in hits.values() for g in genes if strip_prefix(g).upper() in kb.aging_genes})

    target_signs = []
    for g in sorted(targets):
        sign = next((e.sign for e in kb.effects if e.src == name and e.dst == g), None)
        target_signs.append((g, sign or "?"))

    feats = BaselineFeatures(name=name, approved=approved, human_papers=human_papers, drugage=findings,
                             trial=trial, pathway_hits=sorted(hits), aging_targets=aging, provenance=prov)
    return Candidate(name, item, feats, nulls, target_signs, drugage_pmids, not_scored_reason,
                     human_harms=list(harms.values()), human_cohorts=list(cohorts.values()),
                     mechanistic_harm="mechanistic_harm" in kinds, area=area)


def pool(output: dict) -> list[tuple[str, dict | None, str | None]]:
    """The ranker's candidate pool in its own order: scored items by rank, then not_scored."""
    items = sorted(output.get("items", []), key=lambda i: (i.get("rank", 10**9), i.get("name", "")))
    out = [(i["name"], i, None) for i in items]
    seen = {n for n, _, _ in out}
    for ns in output.get("not_scored", []) or []:
        if ns.get("name") not in seen:
            out.append((ns["name"], None, ns.get("reason")))
            seen.add(ns["name"])
    return out


def build_candidates(output: dict, kb: KBIndex, request: dict, area: str | None = None) -> dict[str, Candidate]:
    """`area`: the risk area in plain words for the display text (None = cardiovascular disease)."""
    targets = disease_targets(output, kb)
    return {name: build_candidate(name, item, output, kb, request, reason, targets, area)
            for name, item, reason in pool(output)}


def sections(output: dict, candidates: dict[str, Candidate]) -> dict[str, str] | None:
    """name -> "treatment" | "investigational" when the ranker splits its items into sections (an item's
    `section`), else None (a mixed list). Pool members the ranker did not score get the section their
    approval puts them in, the ranker's own rule (treatment = approved for the disease)."""
    items = output.get("items") or []
    if not any(isinstance(i, dict) and i.get("section") for i in items):
        return None
    out = {i["name"]: str(i.get("section")) for i in items if i.get("section")}
    for name, c in candidates.items():
        out.setdefault(name, "treatment" if c.features.approved else "investigational")
    return out

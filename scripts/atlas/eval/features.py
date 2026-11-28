"""Per-candidate baseline features and the plain, arm-neutral evidence text shown to clinicians.

Every candidate in the ranker's pool (items + not_scored) gets the same treatment: the features are
read from the ranker's output item (when it has one) and from the KB index, never from the item's
rank or score. The display text is built only from these features, so an item reads the same
whichever list it appears in and whether or not the ranker scored it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .baseline import BaselineFeatures, lifespan_findings, lifespan_phrase
from .common import CVD_SYMBOLS, strip_prefix
from .kb import KBIndex

HUMAN_TRIAL_TIERS = {"RCT_Human", "MultipleHumanTrials", "SingleHumanTrial", "MetaAnalysis_Human"}
LABEL_SOURCE = re.compile(r"label|fda|approv", re.I)
TRIAL_SOURCE = re.compile(r"clinicaltrials|nct", re.I)
PMID = re.compile(r"(?:PMID[:\s]*)?\b(\d{6,9})\b")
WINDOW_SYMBOL = {"early": "EarlyWindow", "late": "LateWindow"}


def humanize(symbol: str) -> str:
    """'MTORSignaling' -> 'MTOR signaling', 'CholesterolBiosynthesis' -> 'cholesterol biosynthesis'."""
    words = re.findall(r"[A-Z][A-Z0-9]*(?=[A-Z][a-z])|[A-Z]?[a-z0-9]+|[A-Z][A-Z0-9]*", symbol.replace("_", " "))
    return " ".join(w if w.isupper() and len(w) > 1 else w.lower() for w in words)


def is_human_trial_tier(tier: str | None) -> bool:
    t = str(tier or "")
    return t in HUMAN_TRIAL_TIERS or ("Human" in t and "Animal" not in t and t != "Epidemiological")


def _pmid(reference: str) -> str:
    m = PMID.search(reference or "")
    return m.group(1) if m else ""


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

    @property
    def human(self) -> bool:
        return self.features.approved or bool(self.features.human_papers)

    @property
    def null_only(self) -> bool:
        return bool(self.human_nulls) and not self.human

    @property
    def animal_only(self) -> bool:
        return not self.human and bool(self.drugage_pmids)

    def kinds(self) -> list[str]:
        """Arm-neutral evidence kinds for the packet."""
        out = []
        if self.features.approved:
            out.append("FDA-approved for cardiovascular disease")
        if self.features.human_papers:
            out.append("Human trial")
        if self.human_nulls:
            out.append("Human trial without benefit")
        if self.drugage_pmids:
            out.append("Animal lifespan (DrugAge)")
        if self.targets:
            out.append("Mechanism")
        return out

    def evidence_text(self) -> str:
        f = self.features
        parts = []
        if f.approved:
            parts.append("FDA-labelled for cardiovascular disease.")
        for p in f.human_papers[:2]:
            year = f" ({p['year']})" if p.get("year") else ""
            ref = f": PMID {p['pmid']}" if p.get("pmid") else (f": {p['reference']}" if p.get("reference") else "")
            parts.append(f"Human trial{year} reporting benefit{ref}.")
        for n in self.human_nulls[:2]:
            ref = f" (PMID {n['pmid']})" if n.get("pmid") else ""
            parts.append(f"Human trial reported no benefit for cardiovascular outcomes{ref}.")
        if f.drugage:
            only = "" if self.human else " Animal studies only; not tested for cardiovascular disease in people."
            parts.append(f"{lifespan_phrase(f.drugage)}.{only}")
        elif self.drugage_pmids:
            parts.append(f"Animal lifespan data in DrugAge ({len(self.drugage_pmids)} "
                         f"paper{'s' if len(self.drugage_pmids) != 1 else ''}) without a consistent gain.")
        if self.targets:
            acts = ", ".join(f"{'lowers' if s == 'Neg' else 'raises'} {strip_prefix(g)}" for g, s in self.targets[:4])
            parts.append(f"Mechanism: {acts}.")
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


def build_candidate(name: str, item: dict | None, output: dict | None, kb: KBIndex, request: dict,
                    not_scored_reason: str | None = None) -> Candidate:
    kinds = set((item or {}).get("evidence_kinds") or [])
    prov: dict[str, str] = {}

    # approved (atlas_v2.py:429-431)
    approved = bool((item or {}).get("approved")) or "approved" in kinds or kb.is_approved_cvd(name)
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

    for route, ev in _route_evidence(item):
        if ev.get("from") != name or not (kb.is_cvd(ev.get("to", "")) or ev.get("to") in CVD_SYMBOLS
                                          or ev.get("to") == (route.get("nodes") or [None])[-1]):
            continue
        if LABEL_SOURCE.search(str(ev.get("source", ""))) or not is_human_trial_tier(ev.get("tier")):
            continue
        if str(ev.get("result", "")).lower() in ("reportednull", "null", "reportedharm"):
            continue
        sign = next((e.sign for e in kb.effects if e.src == name and e.dst == ev.get("to")
                     and any(src["reference"] == str(ev.get("reference")) for src in e.sources)), None)
        if sign is None and len(route.get("nodes") or []) == 2:
            sign = route.get("sign")
        if sign == "Neg":
            add_paper(str(ev.get("reference", "")), ev.get("year"), "ranker route")
    for e in kb.effects:
        if e.src == name and e.sign == "Neg" and kb.is_cvd(e.dst):
            for src in e.sources:
                if is_human_trial_tier(src["tier"]) and not LABEL_SOURCE.search(src["source"]):
                    add_paper(src["reference"], None, src["file"])
    for rec in kb.human_cvd_records(name):
        if rec.get("result") == "ReportedBenefit":
            add_paper(f"PMID:{rec['pmid']}" if rec.get("pmid") else rec["id"], rec.get("year"), rec["file"])
    human_papers = sorted(papers.values(), key=lambda p: p.get("year") or 0, reverse=True)

    nulls = [{"pmid": r.get("pmid"), "id": r["id"]} for r in kb.human_cvd_records(name)
             if r.get("result") == "ReportedNull"]
    nulls += [{"pmid": n.get("pmid")} for n in kb.human_nulls.get(name, [])]
    for _route, ev in _route_evidence(item):
        if ev.get("from") == name and str(ev.get("result", "")).lower() in ("reportednull", "null"):
            nulls.append({"pmid": _pmid(str(ev.get("reference", "")))})

    # DrugAge (atlas_v2.py:320-346)
    rows = kb.drugage_rows(name)
    itp = any(r.get("ITP") == "Yes" for r in rows)
    findings = lifespan_findings(rows, itp)
    if not rows and isinstance((item or {}).get("animal_lifespan"), dict):
        alt = item["animal_lifespan"].get("findings")
        if isinstance(alt, list) and all(isinstance(x, dict) and "tier" in x for x in alt):
            findings = alt
            prov["drugage"] = "ranker animal_lifespan.findings"
    prov.setdefault("drugage", "DrugAge CSV" if rows else "none")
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
    return Candidate(name, item, feats, nulls, target_signs, drugage_pmids, not_scored_reason)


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


def build_candidates(output: dict, kb: KBIndex, request: dict) -> dict[str, Candidate]:
    return {name: build_candidate(name, item, output, kb, request, reason) for name, item, reason in pool(output)}

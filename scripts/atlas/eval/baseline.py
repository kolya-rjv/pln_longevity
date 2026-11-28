"""The ALIS atlas v2 orderings, re-implemented from the source read as data.

Source: rejuve-bio/chatbot-ALIS @ 2b492e4, app/services/atlas_v2.py (never executed here).
Line numbers below refer to that file. What is reproduced exactly and what is approximated is
listed in FIELD_PROVENANCE and written into REPORT.md; this module only holds the ordering logic,
which is reproduced exactly. The features it sorts on come from features.py.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass, field

ALIS_SOURCE = "rejuve-bio/chatbot-ALIS@2b492e4:app/services/atlas_v2.py"

# atlas_v2.py:52-60
MAX_TREATMENT_CLASSES = 3
RANKING_POOL = 8
MAX_INVESTIGATIONAL = 10
MAX_ANIMAL_ONLY = 3
MIN_MEDIAN_GAIN = 5.0

# atlas_v2.py:210-216
SPECIES = {"Mus musculus": "Mouse", "Rattus norvegicus": "Rat", "Drosophila melanogaster": "Fly",
           "Caenorhabditis elegans": "Worm", "Saccharomyces cerevisiae": "Yeast",
           "Acheta domesticus": "Cricket", "Brachionus manjavacas": "Rotifer", "Brachionus plicatilis": "Rotifer",
           "Podospora anserina": "Fungus (Podospora)", "Nothobranchius furzeri": "Killifish",
           "Musca domestica": "Housefly", "Daphnia pulex": "Water flea", "Bombyx mori": "Silkworm",
           "Apis mellifera": "Honeybee"}
SPECIES_TIER = {"Mus musculus": 0, "Rattus norvegicus": 0, "Drosophila melanogaster": 1, "Caenorhabditis elegans": 2}
EVIDENCE_ORDER = {"human_and_animal": 0, "human": 1, "animal": 2}


def lifespan_findings(evidence: list[dict], itp_validated: bool) -> list[dict]:
    """atlas_v2.py:320-346, line for line. `evidence` rows carry the DrugAge CSV columns
    avg_lifespan_change_percent, species, pubmed_id, gender."""
    by_species: dict[str, list[tuple[float, dict]]] = {}
    for e in evidence or []:
        try:
            pct = float(e.get("avg_lifespan_change_percent"))
        except (TypeError, ValueError):
            continue
        by_species.setdefault(e.get("species") or "Unknown organism", []).append((pct, e))
    findings = []
    for species, results in by_species.items():
        positive = [(pct, e) for pct, e in results if pct > 0]
        negative = [pct for pct, _ in results if pct < 0]
        if len(positive) <= len(negative):
            continue
        median = statistics.median(pct for pct, _ in positive)
        if median < MIN_MEDIAN_GAIN:
            continue
        studies = sorted({e.get("pubmed_id") for _, e in positive if e.get("pubmed_id")})
        sexes = {e.get("gender") for _, e in positive} & {"Male", "Female"}
        findings.append({"species": species, "tier": SPECIES_TIER.get(species, 3), "median": median,
                         "studies": len(studies), "pmids": studies, "both_sexes": len(sexes) == 2,
                         "itp": itp_validated and species == "Mus musculus"})
    return sorted(findings, key=lambda f: (f["tier"], not f["itp"], -f["studies"], not f["both_sexes"], -f["median"]))


def lifespan_phrase(findings: list[dict]) -> str:
    """atlas_v2.py:349-356."""
    parts = []
    for f in findings[:2]:
        notes = (["ITP-validated"] if f["itp"] else []) + ([f"{f['studies']} studies"] if f["studies"] > 1 else [])
        parts.append(f"{SPECIES.get(f['species'], f['species'])} lifespan +{f['median']:.0f}%"
                     + (f" ({', '.join(notes)})" if notes else ""))
    return "Animal model: " + "; ".join(parts)


@dataclass
class BaselineFeatures:
    """What atlas_v2._item (lines 419-485) computes per candidate, before it sorts."""
    name: str
    approved: bool = False                              # line 429-431
    human_papers: list = field(default_factory=list)    # line 433: [{pmid, year, title}], newest first
    drugage: list = field(default_factory=list)         # line 441: lifespan findings (empty = no DrugAge)
    trial: bool = False                                 # line 466-467: an active trial naming it
    pathway_hits: list = field(default_factory=list)    # line 434: risk pathways holding a drug target
    aging_targets: list = field(default_factory=list)   # line 438: GenAge / CellAge genes among the hits
    review_human: bool = False                          # line 444: Evipedia benefit High / Medium
    evipedia: bool = False                              # line 410: found by the Evipedia search
    benefit: bool = False                               # line 440: Evipedia benefit for the disease
    excluded: str | None = None                         # line 421-427: contraindicated / withdrawn / not marketed
    provenance: dict = field(default_factory=dict)

    def evidence(self) -> str:
        """atlas_v2.py:448-449."""
        human = self.approved or bool(self.human_papers) or self.review_human
        return "human_and_animal" if human and self.drugage else "human" if human else "animal"

    def kinds(self) -> int:
        """atlas_v2.py:478."""
        return sum([self.approved, bool(self.human_papers), bool(self.drugage), bool(self.trial)])


def admitted(f: BaselineFeatures, aging_risk: bool = False) -> tuple[bool, str]:
    """atlas_v2.py:421-446: the fixed rules that drop a candidate before sorting."""
    if f.excluded:
        return False, f.excluded
    if not (f.approved or f.human_papers or f.pathway_hits or (aging_risk and (f.drugage or f.evipedia))):
        return False, "no approval, no human paper, no pathway hit (line 436)"
    if f.evipedia and not (f.drugage or f.approved or f.human_papers or f.benefit):
        return False, "Evipedia-only without benefit (line 442)"
    if not (f.approved or f.human_papers or f.drugage or f.benefit):
        return False, "no approval, human paper, DrugAge finding or Evipedia benefit (line 446)"
    return True, ""


def rank_key(f: BaselineFeatures) -> tuple:
    """atlas_v2.py:479-483, the investigational sort key."""
    best = f.drugage[0] if f.drugage else None
    newest = f.human_papers[0].get("year") if f.human_papers else "0"
    return (-f.kinds(), EVIDENCE_ORDER[f.evidence()], -len(f.aging_targets), -len(f.pathway_hits),
            best["tier"] if best else 9, not (best and best["itp"]), -(best["studies"] if best else 0),
            -int(newest or 0),
            -(best["median"] if best else 0))


def order_investigational(features: list[BaselineFeatures], aging_risk: bool = False) -> dict:
    """atlas_v2.py:487-495. Python's sort is stable, so ties keep the input order; ALIS's input order
    is its candidates dict (Evipedia hits, then NCBI, then DrugAge, line 409-414). The harness feeds the
    pool in name order (arms.AtlasV2Arm) and says so in the report.

    Returns the displayed list (`kept`, after the animal-only cap and the cut at 10), the full sorted
    order before cap and cut (`sorted`), what the cap removed (`capped`), what the cut removed (`cut`)
    and what the rules dropped (`dropped`)."""
    admitted_items, dropped = [], []
    for f in features:
        ok, why = admitted(f, aging_risk)
        if ok:
            admitted_items.append(f)
        else:
            dropped.append({"name": f.name, "reason": why})
    ordered = sorted(admitted_items, key=rank_key)
    kept, capped, animal_only = [], [], 0
    for f in ordered:
        if f.evidence() == "animal":
            animal_only += 1
            if animal_only > MAX_ANIMAL_ONLY:
                capped.append(f.name)
                continue
        kept.append(f.name)
    return {"kept": kept[:MAX_INVESTIGATIONAL], "cut": kept[MAX_INVESTIGATIONAL:], "capped": capped,
            "sorted": [f.name for f in ordered], "dropped": dropped,
            "keys": {f.name: list(rank_key(f)) for f in ordered}}


def order_treatments(classes: list[dict]) -> dict:
    """atlas_v2.py:164-179: approved drug classes, by active-trial rank then label-count rank, top 3.

    `classes` is [{"name", "drugs", "label_count", "trial_count"}] in the order ALIS builds its
    groups (approved drugs sorted by name, line 133, grouped at line 151-156). label_count is the
    sum of openFDA label counts of the class's drugs (line 161-162); trial_count is the number of
    active ClinicalTrials.gov trials for the class's first ten drugs (line 158-159)."""
    pool = sorted(classes, key=lambda c: -c["label_count"])[:RANKING_POOL]

    def ranks(values: list[int]) -> list[int]:  # line 170-175
        order = sorted(range(len(values)), key=lambda i: -values[i])
        out = [0] * len(values)
        for rank, i in enumerate(order):
            out[i] = rank
        return out

    label_rank = ranks([c["label_count"] for c in pool])
    trial_rank = ranks([c["trial_count"] for c in pool])
    order = sorted(range(len(pool)), key=lambda i: (trial_rank[i], label_rank[i]))
    return {"top": [pool[i]["name"] for i in order[:MAX_TREATMENT_CLASSES]],
            "sorted": [pool[i]["name"] for i in order]}


# Which inputs of the key are reproduced exactly, and what stands in for the rest. REPORT.md prints
# this table; each entry names the atlas_v2.py lines it covers.
FIELD_PROVENANCE = [
    {"field": "sort key, animal-only cap (3), cut (10), tie order", "lines": "478-495, 52-60",
     "status": "exact", "used": "baseline.rank_key / order_investigational, line for line; full ties keep "
     "the input order, which the harness makes alphabetical (never the ranker's order, which would leak into the "
     "baseline); ALIS keeps its Evipedia / NCBI / DrugAge search order (409-414)"},
    {"field": "admission rules", "lines": "419-446",
     "status": "exact logic, partial inputs", "used": "baseline.admitted; the contraindication, withdrawn and "
     "marketed checks (421-427) have no data here and never drop a candidate"},
    {"field": "approved", "lines": "429-431",
     "status": "approximated", "used": "the ranker item's `approved` / evidence_kinds 'approved', or an "
     "(Approved <compound> <CVD subtype>) fact; ALIS reads the openFDA label indication and an LLM 'general "
     "scope' check (label_use)"},
    {"field": "human_papers (bool) and newest human paper year", "lines": "432-433; paper_check.py:69-94",
     "status": "approximated", "used": "human studies already in the KB for this compound on the disease: "
     "compound->disease Effect links with a human-trial tier (RCT_Human, MultipleHumanTrials, "
     "SingleHumanTrial) and sign Neg, plus human_evidence.metta records with (result ReportedBenefit) on a "
     "CVD outcome (CVD = the ranker's disease_targets); a null or harmful result does not count (paper_check "
     "requires benefit == yes), but harm is shown in the packet. Observational (Epidemiological) studies are "
     "shown and not counted; ALIS's paper check may count some. Year from "
     "the evidence entry, a (PublicationYear) fact or a data/atlas snapshot; 0 when unknown. ALIS searches "
     "PubMed live and has an LLM check each abstract"},
    {"field": "DrugAge findings (species tier, ITP, studies, median gain, both sexes)", "lines": "320-346, 441",
     "status": "exact computation, approximated inputs", "used": "baseline.lifespan_findings over the DrugAge "
     "rows of the file the ranker read (engine.drugage_source), matched to names as the ranker matches them; "
     "ITP flag = an ITP row reporting a significant lifespan gain (kb.itp_validated), an approximation of the "
     "chunk-level itp_validated ('mouse, replicated in three labs', line 323); an ITP row with a null result "
     "does not set it. ALIS only considers compounds its vector search returned (374-387), here every pool "
     "compound with DrugAge rows counts"},
    {"field": "trial (active ClinicalTrials.gov trial naming the item)", "lines": "466-467, 478",
     "status": "approximated", "used": "evidence_kinds 'active_trial' or an evidence entry from "
     "ClinicalTrials.gov when the ranker supplies one; otherwise False for every candidate (no live search)"},
    {"field": "pathway_hits", "lines": "434; pathway_service.py:91-100",
     "status": "approximated", "used": "pathways of the request's relevant mechanisms (MechanismPathway) that "
     "contain a target gene of the compound (signed Effect to Gene_*), plus Pathway_* nodes on the item's "
     "routes; ALIS uses Reactome / GO gene sets of its own pathway mapping, all ChEMBL targets (including "
     "unsigned action types) and skips pathways over 400 genes"},
    {"field": "aging_targets", "lines": "359-361, 438",
     "status": "approximated", "used": "genes of the pathway hits that are in GenAge human, GenAge model "
     "organisms (symbol match, no ortholog table), CellAge or the CellAge signatures, from data/; ALIS reads "
     "its gene-grounding service"},
    {"field": "Evipedia review / benefit (review_human, evipedia, benefit)", "lines": "287-294, 439-446",
     "status": "not reproduced", "used": "False for every candidate: Evipedia is not available offline. This "
     "can only lower an item from 'human' to 'animal' or drop an Evipedia-only item"},
    {"field": "candidate pool", "lines": "390-414",
     "status": "replaced by design", "used": "the PLN ranker's pool (items + not_scored) so the comparison "
     "isolates the ordering; ALIS builds its pool from Evipedia, PubMed and DrugAge searches. When the ranker "
     "splits its items into sections, the key runs over the investigational section's pool only: ALIS's own "
     "investigational list does not drop approved drugs (419-485), so this keeps both lists to the same kind "
     "of item"},
    {"field": "treatments ordering (classes)", "lines": "132-207",
     "status": "exact logic, not run", "used": "baseline.order_treatments is exact given label counts and "
     "active-trial counts per RxClass class; none of these three inputs is in the KB, so the treatments "
     "section is not compared (the investigational key already ranks approved drugs first by kinds count)"},
]

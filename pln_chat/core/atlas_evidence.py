"""The evidence rules of the atlas, for any risk area: source records -> facts and signed links (MeTTa text).

One rule set for two callers (docs/atlas_pln/CONTRACT.md, "Risk areas" and "Audit mode"):

* `scripts/atlas/build_risk_pools.py` builds every risk area's pool from the committed snapshots;
* `core/atlas_audit.py` builds the evidence of one compound for one risk area at request time, when the knowledge base
  does not hold it.

Both call `assemble_compound` and `render_evidence`, so a curated and an audited candidate get the same links from the
same source facts, and the ranker scores them with the same read-out rule. The compound -> gene rules and every truth
value rule are those of the cardiovascular build (`scripts/atlas/build_compounds.py`); `tests/test_atlas_risk_pools.py`
checks the two files state the same constants.

What is decided here, and nothing else:

* Compound -> Gene: ChEMBL mechanism `action_type` through `ACTION_SIGN` (the contract's table); strength 0.9 for a direct
  interaction, 0.7 otherwise; tier by the molecule's ChEMBL max phase. A complex is not linked per subunit.
* Approved: `(Approved <C> <D>)` when TWO structured sources agree: ChEMBL lists a phase-4 indication whose MeSH descriptor
  is in the risk area's descriptor set (`data/atlas/risk_areas.json`: the area's root descriptors and everything under
  them in the MeSH tree), AND either NLM MED-RT (RxClass) lists the drug as `may_treat` or `may_prevent` a descriptor of
  the same set, or the INDICATIONS section of the drug's FDA label names a MeSH term of the set (the sentence is kept).
  ChEMBL alone is not enough: its DailyMed text mining also picks up a disease named in a label's warnings (celecoxib
  for stroke); MED-RT alone is not enough either (it has no osteoporosis use for zoledronic acid). A curated FDA-label
  record (set id and the indication sentence) is the third way in, as for colchicine in the cardiovascular build.
* Compound -> Disease: the approved indication is one Neg link at the approval tier, MultipleHumanTrials; its strength is
  the floor 0.5 unless a hand-verified outcome record grades it by the saturating ratio rule (`hr_strength_saturating`,
  k read from the cardiovascular file: one k for every risk area). A record grades a link only at the disease node its
  trial's population and endpoint belong to. At a subtype with no trial of its own the link keeps the floor, bounded
  from above by the compound's landmark ratio in the parent area (use `indication_ceiling`): the floor is an assumption
  ("a typical proven effect"), and an assumption never outranks the compound's own measured effect. A human study of a compound that is not approved for
  the disease is its own link (benefit Neg, harm Pos) at its design's tier, or a `HumanNull` fact when it found nothing.
* Evidence units: every approval link of one compound carries the same `EvidenceId` (the approval is one piece of evidence
  however many disease nodes it is filed under), and a link graded by a trial carries that trial's id, so the ranker never
  revises one approval or one trial with itself across a disease and its subtypes.
* Registered trials (ClinicalTrials.gov) are never turned into a link here. The registry indexes a trial by the condition
  of its POPULATION, not by what its primary outcome measures (a cardiovascular-safety trial of a diabetes drug is filed
  under diabetes), and it does not record which direction is benefit; so a registered ratio is reported for review
  (`registered_trials`) and scored only once a curator has filed it as an outcome record.

Standard library only; no network (the callers fetch).
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

__all__ = [
    "ACTION_SIGN", "LINKABLE_TARGET_TYPES", "STRENGTH", "FLOOR", "INDICATION_CATEGORY", "DESIGN_CATEGORY",
    "RANDOMIZED_DESIGNS", "DESIGN_LABEL", "DIRECTION_SIGN", "RiskArea", "load_risk_areas", "load_confidences", "read_k",
    "hr_strength_saturating", "mechanism_category", "gene_symbol", "compound_symbol", "mstr", "num", "stv",
    "approval_unit", "assemble_compound", "render_evidence", "effect_lines", "norm_label", "RISK_AREAS_JSON",
    "DIAGNOSTIC_ATC_PREFIXES", "EvidenceRuleError",
]

_REPO = Path(__file__).resolve().parents[2]
RISK_AREAS_JSON = _REPO / "data" / "atlas" / "risk_areas.json"
CALIBRATION = _REPO / "kb/rules/epistemic_calibration.metta"
CVD_COMPOUNDS = _REPO / "atlas_compounds_cvd.metta"

# ── the cardiovascular build's rules, restated (scripts/atlas/build_compounds.py; a test compares them) ───────────

ACTION_SIGN = {
    "INHIBITOR": "Neg", "ANTAGONIST": "Neg", "BLOCKER": "Neg", "NEGATIVE MODULATOR": "Neg",
    "AGONIST": "Pos", "ACTIVATOR": "Pos", "POSITIVE MODULATOR": "Pos", "OPENER": "Pos",
}
LINKABLE_TARGET_TYPES = frozenset({"SINGLE PROTEIN", "PROTEIN FAMILY"})
STRENGTH = {"compound_gene_direct": 0.9, "compound_gene_indirect": 0.7, "gene_pathway": 0.8}
FLOOR = 0.5
INDICATION_CATEGORY = "MultipleHumanTrials"
DESIGN_CATEGORY = {"RandomizedControlledTrial": "SingleHumanTrial", "MetaAnalysisOfRCTs": "MultipleHumanTrials",
                   "ObservationalCohort": "Epidemiological"}
RANDOMIZED_DESIGNS = frozenset({"RandomizedControlledTrial", "MetaAnalysisOfRCTs"})
DESIGN_LABEL = {"RandomizedControlledTrial": "RCT", "MetaAnalysisOfRCTs": "meta-analysis of RCTs",
                "ObservationalCohort": "cohort"}
DIRECTION_SIGN = {"benefit": "Neg", "harm": "Pos"}
#: outcome-record uses (see `assemble_compound`)
OUTCOME_USES = frozenset({"indication", "indication_floor", "indication_ceiling", "link"})
#: ATC groups of products that are not treatments: V04 diagnostic agents, V08 contrast media, V09 diagnostic
#: radiopharmaceuticals. A molecule all of whose ATC codes lie here is no candidate (an amyloid PET tracer is "indicated"
#: in Alzheimer's disease).
DIAGNOSTIC_ATC_PREFIXES = ("V04", "V08", "V09")
#: how much of an FDA label sentence an ApprovedSource atom quotes (the whole sentence is in the snapshot's `fda` records;
#: PeTTa's memory at load grows with the text it parses, so the generated file keeps strings short)
LABEL_QUOTE_CHARS = 160

SYMBOL_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,120}\Z")


class EvidenceRuleError(ValueError):
    """A record the rules refuse (it would state something the sources do not)."""


def hr_strength_saturating(hr: float, k: float) -> float:
    """evidence_calibration.metta `(hr->strength-saturating $hr $k)`: x = |ln hr|, s = x / (x + k)."""
    if not (hr > 0 and k > 0):
        raise EvidenceRuleError(f"the saturating rule needs a ratio > 0 and k > 0, not {hr}, {k}")
    x = abs(math.log(hr))
    return x / (x + k)


def mechanism_category(max_phase: Optional[float]) -> str:
    if max_phase is not None and max_phase >= 4:
        return "MultipleHumanTrials"
    if max_phase is not None and max_phase >= 1:
        return "SingleHumanTrial"
    return "InVitro"


def load_confidences(path: Path = CALIBRATION) -> dict[str, float]:
    text = Path(path).read_text(encoding="utf-8")
    return {cat: float(n) for cat, n in re.findall(r"^\(=\s*\(evidence-confidence\s+(\S+)\)\s+([0-9.]+)\)", text, flags=re.M)}


_K_RE = re.compile(r"^\(OutcomeRatioHalfSaturation\s+([0-9.]+)\)", re.M)


def read_k(text: Optional[str] = None) -> float:
    """k of the saturating rule, as the cardiovascular file states it (`(OutcomeRatioHalfSaturation <k>)`): one k for
    every risk area, so a hazard ratio means the same strength whatever the disease."""
    if text is None:
        text = CVD_COMPOUNDS.read_text(encoding="utf-8")
    m = _K_RE.search(text)
    if not m:
        raise EvidenceRuleError("atlas_compounds_cvd.metta states no (OutcomeRatioHalfSaturation <k>)")
    return float(m.group(1))


def gene_symbol(hgnc: str) -> str:
    return "Gene_" + re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9_]+", "_", hgnc.strip())).strip("_")


def compound_symbol(name: str) -> str:
    """CamelCase of an INN / ChEMBL preferred name ("ZOLEDRONIC ACID" -> ZoledronicAcid, "INSULIN GLARGINE" ->
    InsulinGlargine): the contract's form for a compound the knowledge base has no name for yet. Empty when the name
    holds no letter to start a symbol with."""
    t = unicodedata.normalize("NFKD", name)
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    tokens = [x for x in re.split(r"[^A-Za-z0-9]+", t) if x]
    sym = "".join(x[:1].upper() + x[1:].lower() for x in tokens)
    if sym and not sym[0].isalpha():
        sym = "C" + sym
    return sym[:120]


_ASCII = {"–": "-", "—": "-", "−": "-", "·": ".", "≥": ">=", "≤": "<=", "±": "+/-",
          "α": "alpha", "β": "beta", "κ": "kappa", "µ": "u", "μ": "u", "‘": "'", "’": "'",
          "“": "'", "”": "'", "×": "x", "‐": "-", "‑": "-", " ": " "}


def mstr(text: Any) -> str:
    """A MeTTa string literal: ASCII, no double quote, no backslash, parentheses balanced, one line. Everything a source
    or a caller wrote passes through here before it reaches MeTTa text."""
    t = str(text).replace("\\", "/").replace('"', "'")
    for k, v in _ASCII.items():
        t = t.replace(k, v)
    t = unicodedata.normalize("NFKD", t)
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    t = re.sub(r"\s+", " ", t).strip()
    t = "".join(ch if 32 <= ord(ch) < 127 else "?" for ch in t)
    return f'"{_balanced(t)}"'


def _balanced(text: str) -> str:
    """`text` with every parenthesis that has no partner turned into a square bracket. A label sentence cut at its length
    limit, or one that numbers its items "1) ... 2) ...", would otherwise leave the atom unbalanced for every reader that
    counts parentheses without reading strings (ontology/inventory.py does); a balanced string reads the same to all."""
    out = list(text)
    open_at: list[int] = []
    for i, ch in enumerate(text):
        if ch == "(":
            open_at.append(i)
        elif ch == ")":
            if open_at:
                open_at.pop()
            else:
                out[i] = "]"
    for i in open_at:
        out[i] = "["
    return "".join(out)


def num(x: float) -> str:
    return repr(round(float(x), 6))


def stv(s: float, c: float) -> str:
    if not (0.0 <= s <= 1.0 and 0.0 < c < 1.0):
        raise EvidenceRuleError(f"not a usable truth value: ({s}, {c})")
    return f"(stv {num(s)} {num(c)})"


def norm_label(text: str) -> str:
    """ALIS's normalisation of a risk name (atlas_v2.py): lower case, every non-alphanumeric a space, spaces collapsed.
    "Cardiovascular disease, including congestive cardiac failure" and the same without the comma are one label."""
    return " ".join("".join(ch if ch.isalnum() else " " for ch in text.lower()).split())


# ── risk areas ──────────────────────────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class RiskArea:
    """One risk area of `data/atlas/risk_areas.json`: its KB symbol, the names ALIS sends for it, and its MeSH descriptor
    set (the root descriptors and everything under them, minus the excluded ones)."""
    symbol: str
    labels: tuple[str, ...] = ()
    roots: tuple[str, ...] = ()
    descriptor_ids: frozenset = frozenset()
    trial_condition: str = ""
    display: str = ""

    def covers(self, mesh_id: Optional[str]) -> bool:
        return bool(mesh_id) and mesh_id in self.descriptor_ids


def load_risk_areas(path: Optional[Path] = None) -> dict[str, RiskArea]:
    data = json.loads(Path(path or RISK_AREAS_JSON).read_text(encoding="utf-8"))
    out: dict[str, RiskArea] = {}
    for a in data.get("areas", []):
        sym = a["symbol"]
        if not SYMBOL_RE.match(sym):
            raise EvidenceRuleError(f"risk area symbol {sym!r} is not a KB symbol")
        out[sym] = RiskArea(symbol=sym, labels=tuple(a.get("alis_names") or ()), roots=tuple(r["id"] for r in a.get("roots") or ()),
                            descriptor_ids=frozenset(d["id"] for d in a.get("descriptors") or ()),
                            trial_condition=a.get("trial_condition") or "", display=a.get("display") or sym)
    return out


# ── one compound, one or more risk areas ────────────────────────────────────────────────────────────────────────

def approval_unit(ap: dict, chembl_id: Optional[str] = None) -> str:
    """The evidence id every approval link of one compound shares: `<ChEMBL id>:phase4` for a ChEMBL indication, the FDA
    set id for a label approval. Each is written in the link's own EffectSource reference, which is how the ranker tells
    which of two links joining the same pair an id names."""
    if ap.get("kind") == "FDALabel" or not chembl_id:
        return ap["ref"].split(";")[0].split(" effective ")[0].rsplit(" ", 1)[0] if ap.get("kind") == "FDALabel" else ap["ref"]
    return f"{chembl_id}:phase4"


def is_diagnostic(rec: dict) -> bool:
    """Not a treatment, by structured fields: ChEMBL's therapeutic flag is false ("an imaging agent, additive etc."); or
    every ATC code of the molecule is in V04 / V08 / V09; or an FDA Established Pharmacologic Class of its label names a
    diagnostic or contrast agent."""
    if rec.get("therapeutic") is False:
        return True
    codes = [c for c in rec.get("atc") or [] if c]
    if codes and all(c.upper().startswith(DIAGNOSTIC_ATC_PREFIXES) for c in codes):
        return True
    return any("diagnostic" in c.lower() or "contrast" in c.lower() for c in rec.get("fda_classes") or [])


def _phase4(rec: dict, area: RiskArea) -> list[dict]:
    out = [i for i in rec.get("indications") or []
           if float(i.get("max_phase_for_ind") or 0) >= 4 and area.covers(i.get("mesh_id"))]
    return sorted(out, key=lambda i: (i["mesh_id"], i.get("drugind_id") or 0))


def _medrt(rec: dict, area: RiskArea) -> list[dict]:
    out = [m for m in rec.get("medrt") or [] if m.get("rela") in ("may_treat", "may_prevent") and area.covers(m.get("mesh_id"))]
    return sorted(out, key=lambda m: (m["mesh_id"], m["rela"]))


# Class-wide language in the hypertension section is not a drug-specific indication.
_GENERIC_BP = re.compile(
    r"lowering blood pressure (?:reduces|lowers) the risk of fatal and non-?fatal cardiovascular events, "
    r"primarily strokes and myocardial infarctions(?: \( *[0-9.]+ *\))?\.?", re.I)


def _label_hits(rec: dict, area: RiskArea) -> list[dict]:
    return sorted((x for x in rec.get("fda") or [] if x.get("area") == area.symbol and x.get("quote")
                   and not _GENERIC_BP.fullmatch(" ".join(x["quote"].split()))),
                  key=lambda x: x["set_id"])


def approval(rec: dict, area: RiskArea, labels: Sequence[dict] = ()) -> tuple[Optional[dict], Optional[str]]:
    """(the approval record, None) or (None, why not).

    ChEMBL phase 4 in the area's descriptor set, CONFIRMED by a second structured source: NLM MED-RT (may_treat or
    may_prevent a descriptor of the set), or the indications section of the drug's FDA label naming a MeSH term of the
    set (`rec["fda"]`: the set id and the sentence, found by `atlas_sources.find_term_sentence`). A curated FDA-label
    record for (compound, area) is the third way in (a use ChEMBL does not file at all).

    The record's `ref` names the sources and becomes the EffectSource reference of the indication link: the ChEMBL id and
    descriptors, then the MED-RT relation, or (when the label is the second source) the label's set id and the sentence."""
    lab = sorted((l for l in labels if l.get("use") == "approval" and area.symbol in (l.get("diseases") or ())),
                 key=lambda l: l["set_id"])
    ch, mr, fda = _phase4(rec, area), _medrt(rec, area), _label_hits(rec, area)
    if ch and (mr or fda):
        ref = f"{rec['molecule_chembl_id']}:phase4:" + ",".join(sorted({i['mesh_id'] for i in ch}))
        heads = sorted({i.get("mesh_heading") or i["mesh_id"] for i in ch})
        if mr:
            ref += "; MED-RT " + ",".join(sorted({f"{m['rela']}:{m['mesh_id']}" for m in mr}))
        else:
            # the label is the second source: its set id and the sentence that names the condition go into the reference
            quote = fda[0]["quote"][:LABEL_QUOTE_CHARS].replace(";", ",")
            ref += f"; FDA set_id:{fda[0]['set_id']} {fda[0].get('brand') or ''}".rstrip() + f"; label: {quote}"
        return {"kind": "ChEMBLIndication", "link_kind": "ChEMBLIndication", "ref": ref, "headings": heads}, None
    if lab:
        ref = "; ".join(f"FDA set_id:{l['set_id']} {l['brand']} effective {l['effective_time']}" for l in lab)
        return {"kind": "FDALabel", "link_kind": "FDALabelIndication", "ref": ref,
                "headings": [l["indication_quote"] for l in lab]}, None
    if ch:
        return None, (f"ChEMBL phase 4 ({', '.join(sorted({i.get('mesh_heading') or i['mesh_id'] for i in ch}))}), which no "
                      f"second source confirms")
    if mr:
        return None, "NLM MED-RT lists a use that ChEMBL does not file as a phase-4 indication in the risk area's MeSH set"
    return None, "no approved indication in the risk area's MeSH set (ChEMBL phase 4 confirmed by NLM MED-RT or the FDA label)"


def outcome_interval(record: dict) -> list[float]:
    """Old snapshots use ci95. Other levels require explicit bounds and coverage."""
    if "ci" in record:
        if "ci95" in record or not 0 < record.get("ci_level", 0) < 1:
            raise EvidenceRuleError("Expected one interval with an explicit fractional ci_level")
        return record["ci"]
    if record.get("ci_level", 0.95) != 0.95:
        raise EvidenceRuleError("ci95 cannot describe a non-95% interval")
    return record["ci95"]


def outcome_note(record: dict) -> str:
    """Describe the measured endpoint even when it only bounds a broader indication."""
    lo, hi = outcome_interval(record)
    level = record.get("ci_level", 0.95)
    label = f"{level:.1%} CI " if level != 0.95 else ""
    measure = record["measure"]
    if measure == "relative risk reduction" and record.get("ratio_derivation"):
        measure = "relative risk"
    comparison = record.get("comparison") or "vs " + (record.get("comparator_kind") or "control")
    endpoint = record.get("endpoint")
    return (f"{measure} {num(record['hr'])} ({label}{num(lo)}-{num(hi)}) {comparison}"
            + (f"; endpoint: {endpoint}" if endpoint else ""))


def _check_outcome(r: dict) -> None:
    if r.get("use") not in OUTCOME_USES:
        raise EvidenceRuleError(f"{r.get('compound')}: unknown outcome use {r.get('use')!r}")
    if r.get("hr") is not None:
        lo, hi = outcome_interval(r)
        if not (0 < lo <= r["hr"] <= hi):
            raise EvidenceRuleError(f"{r['compound']} {r.get('pmid')}: the interval {lo}-{hi} does not hold the ratio {r['hr']}")
        if r.get("endpoint_role") not in ("primary", "secondary"):
            raise EvidenceRuleError(f"{r['compound']} {r.get('pmid')}: a ratio without its endpoint_role")
    if r["design"] not in DESIGN_CATEGORY:
        raise EvidenceRuleError(f"{r['compound']} {r.get('pmid')}: unknown design {r['design']!r}")


def study_strength(r: dict, k: float) -> float:
    """The cardiovascular build's `human_strength`: the saturating rule on a randomized trial's (or RCT meta-analysis's)
    PRIMARY-endpoint ratio; the floor for a secondary endpoint, a study with no ratio, an observational cohort, and a
    combination arm (`combination: true`)."""
    if r.get("hr") is None or r["design"] not in RANDOMIZED_DESIGNS or r.get("endpoint_role") != "primary":
        return FLOOR
    if r.get("combination"):
        return FLOOR                               # a combination arm's ratio is not the drug's: direction only
    return hr_strength_saturating(r["hr"], k)


def study_id(r: dict) -> str:
    return f"PMID:{r['pmid']}" if r.get("pmid") else str(r.get("nct") or "")


def assemble_compound(symbol: str, rec: Optional[dict], targets: dict, areas: Sequence[RiskArea], conf: dict[str, float],
                      k: float, *, outcomes: Sequence[dict] = (), labels: Sequence[dict] = (),
                      principal_subunits: Optional[dict] = None, gene_links: bool = True) -> dict:
    """Every fact and link of one compound for the given risk areas, as plain records.

    `rec` is the compound's ChEMBL record (`atlas_sources.chembl_compound`, plus `medrt` and `atc`), or None for a compound
    ChEMBL does not hold; `targets` the ChEMBL targets of its mechanisms; `outcomes` the curated outcome records that name
    this compound (each with `diseases`); `labels` its curated FDA-label records. `gene_links=False` leaves the
    compound -> gene links out (another file of the stack already states them).

    Returns {"effects", "approved", "nulls", "evidence_ids", "not_linked_mech", "not_approved"}: `effects` are
    {from, to, sign, s, c, kind, ref, cat, layer}; `not_approved` maps an area to why the compound is not Approved there."""
    if not SYMBOL_RE.match(symbol):
        raise EvidenceRuleError(f"{symbol!r} is not a KB symbol")
    effects: list[dict] = []
    approved: list[dict] = []
    nulls: list[dict] = []
    evidence_ids: list[dict] = []
    not_linked: list[dict] = []
    not_approved: dict[str, str] = {}
    principal_subunits = principal_subunits or {}
    for r in outcomes:
        _check_outcome(r)

    if rec is not None and gene_links:
        seen: set[str] = set()
        for m in sorted(rec.get("mechanisms") or [], key=lambda m: (m.get("mec_id") or 0)):
            t = targets.get(m.get("target_chembl_id") or "", {})
            act = (m.get("action_type") or "").upper()
            ref_base = f"{rec['molecule_chembl_id']}:{act}:{m.get('target_chembl_id')}"
            human = t.get("organism") == "Homo sapiens"
            genes = sorted({c["hgnc_symbol"] for c in t.get("components", []) if c.get("hgnc_symbol")}) if human else []
            if act not in ACTION_SIGN:
                not_linked.append({"compound": symbol, "ref": ref_base, "why": f"action type {act or 'none'} is not in the contract's sign table"})
                continue
            if not genes:
                not_linked.append({"compound": symbol, "ref": ref_base, "why": f"target {t.get('pref_name')} ({t.get('organism')}, {t.get('target_type')}) has no human protein gene symbol"})
                continue
            if t.get("target_type") not in LINKABLE_TARGET_TYPES:
                principal = principal_subunits.get(m.get("target_chembl_id") or "")
                if principal is None:
                    not_linked.append({"compound": symbol, "ref": ref_base, "why": f"target {t.get('pref_name')} is a {t.get('target_type')} of {len(genes)} subunits with no curated principal subunit; one link per subunit would count one mechanism {len(genes)} times"})
                    continue
                genes = sorted(principal["genes"])
            cat = mechanism_category(rec.get("max_phase"))
            s = STRENGTH["compound_gene_direct" if m.get("direct_interaction") else "compound_gene_indirect"]
            for g in genes:
                gs = gene_symbol(g)
                if gs in seen:
                    continue
                seen.add(gs)
                effects.append({"from": symbol, "to": gs, "sign": ACTION_SIGN[act], "s": s, "c": conf[cat],
                                "kind": "ChEMBLMechanism", "ref": f"{ref_base}:{g}", "cat": cat, "layer": "compound_gene"})

    by_area: dict[str, list[dict]] = {}
    for r in outcomes:
        for d in r.get("diseases") or ():
            by_area.setdefault(d, []).append(r)
    for area in areas:
        recs = by_area.get(area.symbol, [])
        ap, why = approval(rec or {}, area, labels) if (rec is not None or labels) else (None, "ChEMBL does not hold the compound")
        grading = [r for r in recs if r["use"] == "indication"]
        if ap is None:
            not_approved[area.symbol] = why or ""
            if grading:
                raise EvidenceRuleError(f"{symbol}: an outcome record grades an indication link for {area.symbol}, where the "
                                        f"compound is not Approved ({why})")
        else:
            if len(grading) > 1:
                raise EvidenceRuleError(f"{symbol}/{area.symbol}: more than one outcome record grades the indication link")
            approved.append({"compound": symbol, "disease": area.symbol, **{x: ap[x] for x in ("kind", "ref", "headings")}})
            ref, s = ap["ref"], FLOOR
            unit = approval_unit(ap, (rec or {}).get("molecule_chembl_id"))
            evidence_ids.append({"from": symbol, "to": area.symbol, "id": unit})
            if grading:
                oe = grading[0]
                lo, hi = outcome_interval(oe)
                if not (oe["hr"] < 1.0 and hi < 1.0):
                    raise EvidenceRuleError(f"{symbol}/{area.symbol}: ratio {oe['hr']} ({lo}-{hi}) is not a significant protective effect")
                if oe.get("endpoint_role") != "primary" or oe["design"] not in RANDOMIZED_DESIGNS:
                    raise EvidenceRuleError(f"{symbol}/{area.symbol}: only a randomized primary endpoint grades an indication link")
                s = hr_strength_saturating(oe["hr"], k)
                ref += (f"; {study_id(oe)}; {oe['trial']}; {DESIGN_LABEL[oe['design']]}; {outcome_note(oe)}")
                evidence_ids.append({"from": symbol, "to": area.symbol, "id": study_id(oe)})
            else:
                # no trial in this area's own population: the floor ("assume a typical proven effect"), but an assumption
                # never exceeds a measurement: the compound's landmark ratio in the parent area bounds it from above
                for oe in sorted((r for r in recs if r["use"] == "indication_ceiling" and r.get("hr") is not None
                                  and r["design"] in RANDOMIZED_DESIGNS and r.get("endpoint_role") == "primary"),
                                 key=study_id)[:1]:
                    bound = hr_strength_saturating(oe["hr"], k)
                    if bound < s:
                        s = bound
                        ref += (f"; bounded by its landmark trial in the parent risk area; {study_id(oe)}; {oe['trial']}; "
                                f"{DESIGN_LABEL[oe['design']]}; {outcome_note(oe)}")
                        evidence_ids.append({"from": symbol, "to": area.symbol, "id": study_id(oe)})
            effects.append({"from": symbol, "to": area.symbol, "sign": "Neg", "s": s, "c": conf[INDICATION_CATEGORY],
                            "kind": ap["link_kind"], "ref": ref, "cat": INDICATION_CATEGORY, "layer": "compound_disease"})
        for r in sorted((r for r in recs if r["use"] == "link"), key=lambda r: study_id(r)):
            cat = DESIGN_CATEGORY[r["design"]]
            kind = "PubMed" + r["design"]
            if r["direction"] == "null":
                nulls.append({"compound": symbol, "disease": area.symbol, "id": (r.get("pmid") or r.get("nct")), "cat": cat,
                              "kind": kind})
                continue
            if r["direction"] not in DIRECTION_SIGN:
                raise EvidenceRuleError(f"{symbol} {study_id(r)}: direction {r['direction']!r}")
            ref = study_id(r)
            if r.get("trial"):
                ref += f"; {r['trial']}"
            ref += f"; {DESIGN_LABEL[r['design']]}"
            if r.get("hr") is not None:
                ref += f"; {outcome_note(r)}"
            effects.append({"from": symbol, "to": area.symbol, "sign": DIRECTION_SIGN[r["direction"]], "s": study_strength(r, k),
                            "c": conf[cat], "kind": kind, "ref": ref, "cat": cat, "layer": "compound_disease"})
            evidence_ids.append({"from": symbol, "to": area.symbol, "id": study_id(r)})
    return {"effects": effects, "approved": approved, "nulls": nulls, "evidence_ids": evidence_ids,
            "not_linked_mech": not_linked, "not_approved": not_approved,
            "approval_units": sorted({x["id"] for x in evidence_ids
                                      if x["id"].endswith(":phase4") or x["id"].startswith("FDA set_id:")})}


# ── rendering ───────────────────────────────────────────────────────────────────────────────────────────────────

def effect_lines(e: dict) -> list[str]:
    """The Effect line and its EffectSource sibling (the contract's pair)."""
    for sym in (e["from"], e["to"], e["kind"], e["cat"]):
        if not SYMBOL_RE.match(sym):
            raise EvidenceRuleError(f"{sym!r} is not a KB symbol")
    if e["sign"] not in ("Pos", "Neg"):
        raise EvidenceRuleError(f"sign {e['sign']!r}")
    return [f"(Effect {e['from']} {e['to']} {e['sign']} {stv(e['s'], e['c'])})",
            f"(EffectSource {e['from']} {e['to']} {e['kind']} {mstr(e['ref'])} {e['cat']})"]


def render_evidence(a: dict, *, candidates: Iterable[dict] = (), display: Iterable[dict] = ()) -> list[str]:
    """MeTTa lines of one `assemble_compound` result (several can be concatenated): candidates, display names, approvals,
    links, evidence ids, nulls. Every symbol is checked and every string passes `mstr`."""
    out: list[str] = []
    for c in candidates:
        for sym in (c["disease"], c["name"], c["part"]):
            if not SYMBOL_RE.match(sym):
                raise EvidenceRuleError(f"{sym!r} is not a KB symbol")
        out.append(f"(CandidateFor {c['disease']} {c['name']})")
        if c.get("why"):          # an approved drug's reason is its Approved fact, a geroprotector's the cardiovascular pool's
            out.append(f"(CandidateReason {c['disease']} {c['name']} {c['part']} {mstr(c['why'])})")
    for d in display:
        if not SYMBOL_RE.match(d["symbol"]):
            raise EvidenceRuleError(f"{d['symbol']!r} is not a KB symbol")
        out.append(f"(DisplayName {d['symbol']} {mstr(d['display'])})")
    for ap in sorted(a["approved"], key=lambda x: (x["compound"], x["disease"])):
        out.append(f"(Approved {ap['compound']} {ap['disease']})")
        if ap["kind"] == "FDALabel":
            # a curated label approval: the indication sentence, as the cardiovascular file writes it. A ChEMBL approval's
            # sources are in the EffectSource reference of its indication link (written once, not twice: PeTTa's memory at
            # load grows with the text)
            out.append(f"(ApprovedSource {ap['compound']} {ap['disease']} {ap['kind']} {mstr(ap['ref'] + ' ' + '; '.join(ap['headings']))})")
    for e in sorted(a["effects"], key=lambda e: (e["layer"], e["from"], e["to"], e["kind"], e["ref"])):
        out += effect_lines(e)
    seen: set[tuple] = set()
    for x in sorted(a["evidence_ids"], key=lambda x: (x["from"], x["to"], x["id"])):
        key = (x["from"], x["to"], x["id"])
        if key not in seen:
            seen.add(key)
            out.append(f"(EvidenceId {x['from']} {x['to']} {mstr(x['id'])})")
    for n in sorted(a["nulls"], key=lambda n: (n["compound"], n["disease"], str(n["id"]))):
        if not SYMBOL_RE.match(n["cat"]):
            raise EvidenceRuleError(f"{n['cat']!r} is not an evidence category")
        out.append(f"(HumanNull {n['compound']} {n['disease']} {mstr(n['id'])} {n['cat']})")
    for n in sorted({(n["compound"], n["ref"]): n for n in a["not_linked_mech"]}.values(), key=lambda n: (n["compound"], n["ref"])):
        out.append(f"(MechanismNotLinked {n['compound']} {mstr(n['ref'])} {mstr(n['why'])})")
    return out

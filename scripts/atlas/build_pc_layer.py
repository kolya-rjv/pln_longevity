"""Build the atlas LinAge2 PC layer and pathway layer (workstream A of docs/atlas_pln/CONTRACT.md).

Two committed JSON snapshots are the only inputs, so the build runs offline and is deterministic:

  data/atlas/pc_groups.json   Fong et al. 2025 (LinAge2, npj Aging 11:29, PMC12019333), Supplementary Table 5, as
                              transcribed by the ALIS team (rejuve-bio/chatbot-ALIS @ 2b492e4, data/pc_chunks.py),
                              plus the reviewable maps from its free text to KB symbols.
  data/atlas/pathways.json    the ALIS team's reviewed mechanism -> pathway -> GO / Reactome table
                              (data/pathway_mapping.py @ 2b492e4), plus the signed Pathway -> Mechanism and
                              Mechanism -> Disease links with their PubMed sources, and the links refused.

It writes two MeTTa files at the repository root (their own stack; never `_INFERENCE_STACK`):

  atlas_linage2_pc.metta      PCGroupWindow, PCGroupSex, PCAssociatedDisease, PCAssociatedFactor, PCCauseOfDeath,
                              PCMechanism, PCRecommends, PCScreening, PCPreventiveCare, the disease hierarchy
                              (Inheritance) and complications (ComplicationOf), texts, type declarations.
  atlas_pathways.metta        MechanismPathway, PathwayReactome, PathwayGO, and the Effect / EffectSource pairs.

Truth values are not typed anywhere: confidence is read from the tier table of epistemic_calibration.metta; strength
is the existing `effect->strength` rule of evidence_calibration.metta applied to a cited per-unit ratio (the input the
rule is documented for), or that rule's floor otherwise (see `link_strength`).

    python scripts/atlas/build_pc_layer.py            # regenerate both .metta files
    python scripts/atlas/build_pc_layer.py --check    # exit 1 if a file on disk differs from a fresh build
    python scripts/atlas/build_pc_layer.py snapshot --pc-chunks F --pathway-mapping G --retrieved YYYY-MM-DD
        # refresh the ALIS-derived sections of the two JSONs from downloaded copies of the ALIS files. The files
        # are parsed with `ast` (literals and references to earlier literal assignments only); never executed.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path
from typing import Iterable, Optional

REPO = Path(__file__).resolve().parents[2]
PC_JSON = REPO / "data" / "atlas" / "pc_groups.json"
PATHWAYS_JSON = REPO / "data" / "atlas" / "pathways.json"
PC_METTA = REPO / "atlas_linage2_pc.metta"
PATHWAYS_METTA = REPO / "atlas_pathways.metta"
TIER_FILE = REPO / "kb/rules/epistemic_calibration.metta"

WINDOW_SYMBOL = {"early": "EarlyWindow", "late": "LateWindow", "unspecified": "UnspecifiedWindow"}
SEX_SYMBOL = {"M": "Male", "F": "Female"}
SIGNS = ("Pos", "Neg")
#: CohortStudy (one prospective cohort, tier Epidemiological) was added with the per-area links of 2026-12-06
SOURCE_KINDS = ("ReviewArticle", "MetaAnalysis", "CohortStudy", "RandomizedTrial")
#: the tier each kind of source gives (pathways.json metadata.tier_policy)
SOURCE_TIER = {"ReviewArticle": "MechanisticReview", "MetaAnalysis": "Epidemiological", "CohortStudy": "Epidemiological",
               "RandomizedTrial": "SingleHumanTrial"}
#: the metrics the strength rule is fed with: a ratio of risks per unit of the exposure (an odds ratio is recorded only)
RATIO_METRICS = ("hazard_ratio", "relative_risk")

_TOKEN_SPLIT = re.compile(r"[^A-Za-z0-9]+")
_SYMBOL_OK = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_PC_GROUP = re.compile(r"^PC([1-9][0-9]*)([MF])$")


# ── the naming rule (shared with workstream B; do not change) ────────────────────────────────────────────────

def term_symbol(prefix: str, term: str) -> str:
    """`<prefix>_` + the term split on non-alphanumerics, each token's first character upper-cased and the rest
    kept as is, concatenated: ("Pathway", "mTOR signaling") -> "Pathway_MTORSignaling",
    ("Mech", "Vascular aging (smoking-related)") -> "Mech_VascularAgingSmokingRelated"."""
    tokens = [t for t in _TOKEN_SPLIT.split(term) if t]
    if not tokens:
        raise ValueError(f"term {term!r} has no alphanumeric token")
    return f"{prefix}_" + "".join(t[0].upper() + t[1:] for t in tokens)


def mech_symbol(term: str) -> str:
    return term_symbol("Mech", term)


def pathway_symbol(term: str) -> str:
    return term_symbol("Pathway", term)


# ── truth values: read, never typed ──────────────────────────────────────────────────────────────────────────

def tier_table(path: Path = TIER_FILE) -> dict[str, float]:
    """{EvidenceCategory: confidence} from the `(= (evidence-confidence T) n)` equations of epistemic_calibration."""
    text = "\n".join(line.split(";")[0] for line in path.read_text(encoding="utf-8").splitlines())
    table = {m.group(1): float(m.group(2))
             for m in re.finditer(r"\(=\s*\(evidence-confidence\s+([A-Za-z_][A-Za-z0-9_]*)\)\s+([0-9.]+)\)", text)}
    if not table:
        raise ValueError(f"no evidence-confidence equations in {path}")
    return table


def effect_to_strength(ratio: float) -> float:
    """evidence_calibration.metta's `effect->strength "hazard_ratio"` rule, verbatim (tests/test_atlas_pc_layer.py
    evaluates the MeTTa rule on the same inputs and checks they agree): > 1.5 -> 0.70, > 1.1 -> 0.60, else 0.50."""
    return 0.70 if ratio > 1.5 else (0.60 if ratio > 1.1 else 0.50)


#: effect_size.scale values. The rule is documented for a per-unit hazard ratio (evidence_calibration.metta: "v0
#: buckets a per-unit HR"); only `per_unit` sizes are fed to it. The others are recorded and get the floor.
EFFECT_SCALES = ("per_unit", "categorical", "treatment_contrast")


def link_strength(link: dict) -> float:
    """The strength of a signed link. With a cited per-unit ratio (hazard or relative risk of the outcome per unit of
    the exposure, in the harmful direction; an inverted ratio is recorded as orientation "inverse"), the existing rule.
    Otherwise the rule's floor, `effect->strength` of a null ratio: a review that states a direction with no magnitude,
    and a cited size the rule is not defined for (a yes/no exposure, an extreme-category or treatment contrast)."""
    size = link.get("effect_size")
    if not size:
        return effect_to_strength(1.0)
    scale = size.get("scale")
    if scale not in EFFECT_SCALES:
        raise ValueError(f"{link.get('from')} -> {link.get('to')}: effect_size.scale {scale!r} is not one of {EFFECT_SCALES}")
    if scale != "per_unit" or size.get("metric") not in RATIO_METRICS:
        return effect_to_strength(1.0)
    value = float(size["value"])
    if size.get("orientation") == "inverse":
        value = 1.0 / value
    return effect_to_strength(value)


# ── loading the ALIS files as data ───────────────────────────────────────────────────────────────────────────

def _literal(node: ast.AST, names: dict) -> object:
    """ast.literal_eval extended with references to names bound earlier in the same module to literals."""
    if isinstance(node, ast.Name):
        if node.id not in names:
            raise ValueError(f"reference to unknown name {node.id}")
        return names[node.id]
    if isinstance(node, ast.Dict):
        return {_literal(k, names): _literal(v, names) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.List):
        return [_literal(e, names) for e in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_literal(e, names) for e in node.elts)
    return ast.literal_eval(node)


def read_python_literals(path: Path) -> dict:
    """The module-level literal assignments of a Python file, without executing it."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: dict = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            continue  # the docstring
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            names[stmt.targets[0].id] = _literal(stmt.value, names)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            names[stmt.target.id] = _literal(stmt.value, names)
        else:
            raise ValueError(f"{path}: line {stmt.lineno} is not a literal assignment; refusing to read it")
    return names


def snapshot(pc_chunks: Path, pathway_mapping: Path, retrieved: str) -> None:
    """Refresh the ALIS-derived sections of the two JSONs; the curated sections are kept as they are."""
    rows = read_python_literals(pc_chunks)["PC_CHUNKS"]
    mapping = read_python_literals(pathway_mapping)["PATHWAY_MAPPING"]
    pc = json.loads(PC_JSON.read_text(encoding="utf-8"))
    pc["rows"] = rows
    pc["metadata"]["source"]["retrieved"] = retrieved
    PC_JSON.write_text(json.dumps(pc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    pw = json.loads(PATHWAYS_JSON.read_text(encoding="utf-8"))
    pw["mapping"] = mapping
    pw["metadata"]["source"]["retrieved"] = retrieved
    PATHWAYS_JSON.write_text(json.dumps(pw, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


# ── the model the two files are written from ────────────────────────────────────────────────────────────────

def load_snapshots() -> tuple[dict, dict]:
    return (json.loads(PC_JSON.read_text(encoding="utf-8")),
            json.loads(PATHWAYS_JSON.read_text(encoding="utf-8")))


def mstr(text: str) -> str:
    """A MeTTa string literal. The KB's line-based readers cut at `;`, so a `;` or a `"` in a text is refused."""
    if ";" in text or '"' in text or "\\" in text or "\n" in text:
        raise ValueError(f"text {text!r} holds a character the KB's readers cannot carry")
    return f'"{text}"'


def sym(name: str) -> str:
    if not _SYMBOL_OK.match(name):
        raise ValueError(f"{name!r} is not a plain MeTTa symbol")
    return name


def pc_sex(pc_group: str) -> str:
    m = _PC_GROUP.match(pc_group)
    if not m:
        raise ValueError(f"PC group {pc_group!r} is not PC<n><M|F>")
    return m.group(2)


def _pc_sort_key(row: dict) -> tuple:
    m = _PC_GROUP.match(row["pc_group"])
    return ("MF".index(m.group(2)), int(m.group(1)), list(WINDOW_SYMBOL).index(row["risk_window"]))


def disease_entry(pc: dict, text: str) -> dict:
    try:
        return pc["disease_map"][text]
    except KeyError:
        raise KeyError(f"associated-disease text {text!r} has no entry in disease_map") from None


def disease_ancestors(pc: dict, symbol: str) -> set[str]:
    parents: dict[str, set[str]] = {}
    for child, parent in pc["disease_hierarchy"]:
        parents.setdefault(child, set()).add(parent)
    seen: set[str] = set()
    todo = [symbol]
    while todo:
        for p in parents.get(todo.pop(), ()):
            if p not in seen:
                seen.add(p)
                todo.append(p)
    return seen


def is_cardiovascular(pc: dict, symbol: str) -> bool:
    target = pc["metadata"]["cvd_scope"]["disease_symbol"]
    return symbol == target or target in disease_ancestors(pc, symbol)


def row_disease_symbols(pc: dict, row: dict) -> list[str]:
    out: list[str] = []
    for text in row["diseases"]:
        for s in disease_entry(pc, text).get("diseases", []):
            if s not in out:
                out.append(s)
    return out


def cvd_rows(pc: dict) -> list[dict]:
    """The PC rows whose associated diseases (the structured list) name a cardiovascular disease."""
    return [r for r in pc["rows"] if any(is_cardiovascular(pc, s) for s in row_disease_symbols(pc, r))]


def cvd_mechanism_terms(pc: dict) -> list[str]:
    unmapped = pc["unmapped_mechanisms"]
    out: list[str] = []
    for row in cvd_rows(pc):
        for m in row["mechanisms"]:
            if m not in unmapped and m not in out:
                out.append(m)
    return out


#: the relation each kind of recommended intervention is written with
INTERVENTION_RELATION = {"lifestyle": "PCRecommends", "preventive": "PCPreventiveCare", "screening": "PCScreening"}


def intervention_symbol(pc: dict, text: str) -> tuple[str, str]:
    """('lifestyle' | 'preventive' | 'screening', symbol) for a recommended-intervention text."""
    if text in pc["lifestyle_items"]:
        return "lifestyle", term_symbol("Lifestyle", text)
    if text in pc.get("preventive_items", []):
        return "preventive", term_symbol("Preventive", text)
    prefix = pc["metadata"]["screening_prefix"]
    if not text.startswith(prefix):
        raise ValueError(f"intervention {text!r} is neither a listed lifestyle or preventive item nor a screening item")
    return "screening", term_symbol("Screening", text[len(prefix):])


def factor_symbol(text: str, entry: dict) -> list[str]:
    return list(entry.get("factors", []))


# ── writers ──────────────────────────────────────────────────────────────────────────────────────────────────

def _header(lines: list[str], title: str, body: Iterable[str]) -> None:
    lines.append(f";; {title}")
    lines.append(";; GENERATED by scripts/atlas/build_pc_layer.py from the committed JSON snapshots; do not edit by hand.")
    for b in body:
        lines.append(f";; {b}" if b else ";;")
    lines.append("")


def build_pc_metta(pc: dict) -> str:
    meta = pc["metadata"]
    src = meta["source"]
    rows = sorted(pc["rows"], key=_pc_sort_key)
    L: list[str] = []
    _header(L, "atlas_linage2_pc.metta: the LinAge2 PC groups (atlas workstream A, docs/atlas_pln/CONTRACT.md)", [
        "",
        f"Source: {meta['paper']['citation']}, {meta['paper']['table']}.",
        f"  PMID {meta['paper']['pmid']}, {meta['paper']['pmcid']}, DOI {meta['paper']['doi']}.",
        f"Transcription used: {src['repository']} @ {src['commit']}, {src['path']} (retrieved {src['retrieved']},",
        f"  {src['url']}); read as data, never executed. Snapshot: data/atlas/pc_groups.json, which also holds",
        "  every free-text -> symbol map below, what could and could not be checked against the paper, and why.",
        "The table has no row ids; a row is (PC group, risk window).",
        "",
        "Non-chaining facts: relevance and context for the atlas ranker. Nothing here is a sign. The disease",
        "hierarchy (Inheritance) is what lets a route ending at a subtype count for CardiovascularDisease.",
        "Risk windows: EarlyWindow / LateWindow per the contract; UnspecifiedWindow for the four rows whose window",
        "ALIS's transcription leaves unspecified (not verified against the table: it may be blank there, or unread).",
        "Counting them for either window is an assumption (a contract addition, flagged in the workstream report).",
        "A mechanism the table calls Indeterminate gets no PCMechanism atom (pc_groups.json, unmapped_mechanisms).",
        "Load after system_types.metta. Own stack only; never in _INFERENCE_STACK or another existing stack.",
    ])

    L.append(";; ── types ──")
    for t in ("PCGroup", "RiskWindow", "Disease", "RiskFactor", "LinAge2Mechanism", "ScreeningRecommendation",
              "PreventiveRecommendation"):
        L.append(f"(: {t} Type)")
    for p, sig in (("PCGroupWindow", "PCGroup RiskWindow"), ("PCGroupSex", "PCGroup Atom"),
                   ("PCAssociatedDisease", "PCGroup RiskWindow Disease"),
                   ("PCAssociatedFactor", "PCGroup RiskWindow RiskFactor"),
                   ("PCCauseOfDeath", "PCGroup RiskWindow Disease"),
                   ("PCMechanism", "PCGroup RiskWindow LinAge2Mechanism"),
                   ("PCRecommends", "PCGroup RiskWindow Intervention"),
                   ("PCScreening", "PCGroup RiskWindow ScreeningRecommendation"),
                   ("PCPreventiveCare", "PCGroup RiskWindow PreventiveRecommendation"),
                   ("ComplicationOf", "Disease Disease"),
                   ("MechanismText", "LinAge2Mechanism String"), ("LifestyleText", "Intervention String"),
                   ("ScreeningText", "ScreeningRecommendation String"),
                   ("PreventiveText", "PreventiveRecommendation String"), ("FactorText", "RiskFactor String"),
                   ("DiseaseText", "Disease String")):
        L.append(f"(: {p} (-> {sig} Atom))")
    for w in WINDOW_SYMBOL.values():
        L.append(f"(: {w} RiskWindow)")
    L.append("")

    # collect symbols
    pcs = sorted({r["pc_group"] for r in rows}, key=lambda g: ("MF".index(pc_sex(g)), int(_PC_GROUP.match(g).group(1))))
    diseases: dict[str, str] = {}
    factors: dict[str, list[str]] = {}
    mechs: dict[str, str] = {}
    by_kind: dict[str, dict[str, str]] = {k: {} for k in INTERVENTION_RELATION}
    for r in rows:
        for text in r["diseases"]:
            e = disease_entry(pc, text)
            for s in e.get("diseases", []):
                diseases.setdefault(s, e.get("disease_text", {}).get(s, text))
            for f in e.get("factors", []):
                factors.setdefault(f, [])
                if text not in factors[f]:
                    factors[f].append(text)
        for text in r["causes_of_death"]:
            s = pc["cause_of_death_map"][text]
            if s:
                diseases.setdefault(s, text)
        for m in r["mechanisms"]:
            if m not in pc["unmapped_mechanisms"]:
                mechs[mech_symbol(m)] = m
        for text in r["interventions"]:
            kind, s = intervention_symbol(pc, text)
            by_kind[kind][s] = text
    for child, parent in [*pc["disease_hierarchy"], *pc.get("disease_complications", [])]:
        diseases.setdefault(child, child)
        diseases.setdefault(parent, parent)

    L.append(";; ── PC groups (sex from the name: M male, F female) ──")
    for g in pcs:
        L.append(f"(: {sym(g)} PCGroup)")
        L.append(f"(PCGroupSex {g} {SEX_SYMBOL[pc_sex(g)]})")
    L.append("")
    L.append(";; ── LinAge2 mechanism categories (the table's text kept beside each symbol) ──")
    for s in sorted(mechs):
        L.append(f"(: {sym(s)} LinAge2Mechanism)")
        L.append(f"(MechanismText {s} {mstr(mechs[s])})")
    L.append("")
    L.append(";; ── diseases (KB symbols reused where they exist; the first text the table uses for each) ──")
    for s in sorted(diseases):
        L.append(f"(: {sym(s)} Disease)")
        L.append(f"(DiseaseText {s} {mstr(diseases[s])})")
    L.append("")
    L.append(";; ── disease hierarchy (child is a kind of parent): pc_groups.json disease_hierarchy and its notes ──")
    notes = pc.get("disease_hierarchy_notes", {})
    for child, parent in pc["disease_hierarchy"]:
        note = notes.get(f"{child}->{parent}")
        if note:
            L.append(f";; {note}")
        L.append(f"(Inheritance {sym(child)} {sym(parent)})")
    for name in sorted(k for k in notes if "->" not in k):
        L.append(f";; {name}: {notes[name]}")
    L.append("")
    if pc.get("disease_complications"):
        L.append(";; ── complications: pc_groups.json disease_complications ──")
        L.append(f";; {pc['disease_complications_note']}")
        for child, parent in pc["disease_complications"]:
            L.append(f"(ComplicationOf {sym(child)} {sym(parent)})")
        L.append("")
    L.append(";; ── sociological and behavioural factors the table lists beside the diseases ──")
    for s in sorted(factors):
        L.append(f"(: {sym(s)} RiskFactor)")
        for text in sorted(factors[s]):
            L.append(f"(FactorText {s} {mstr(text)})")
    L.append("")
    for kind, title, typ, text_rel in (
            ("lifestyle", "lifestyle items (contract: Lifestyle_<CamelCase>)", "Intervention", "LifestyleText"),
            ("preventive", "preventive medical measures (not lifestyle; kept apart in PCPreventiveCare)",
             "PreventiveRecommendation", "PreventiveText"),
            ("screening", "screening items (not lifestyle; kept apart in PCScreening)", "ScreeningRecommendation",
             "ScreeningText")):
        L.append(f";; ── recommended interventions: {title} ──")
        for s in sorted(by_kind[kind]):
            L.append(f"(: {sym(s)} {typ})")
            L.append(f"({text_rel} {s} {mstr(by_kind[kind][s])})")
        L.append("")

    L.append(";; ── the rows ──")
    for r in rows:
        g, w = r["pc_group"], WINDOW_SYMBOL[r["risk_window"]]
        L.append(f";; {g} {r['risk_window']}")
        L.append(f"(PCGroupWindow {g} {w})")
        seen: set[str] = set()
        for text in r["diseases"]:
            for s in disease_entry(pc, text).get("diseases", []):
                if s not in seen:
                    seen.add(s)
                    L.append(f"(PCAssociatedDisease {g} {w} {s})")
        seen = set()
        for text in r["diseases"]:
            for s in disease_entry(pc, text).get("factors", []):
                if s not in seen:
                    seen.add(s)
                    L.append(f"(PCAssociatedFactor {g} {w} {s})")
        seen = set()
        for text in r["causes_of_death"]:
            s = pc["cause_of_death_map"][text]
            if s and s not in seen:
                seen.add(s)
                L.append(f"(PCCauseOfDeath {g} {w} {s})")
        for m in r["mechanisms"]:
            if m not in pc["unmapped_mechanisms"]:
                L.append(f"(PCMechanism {g} {w} {mech_symbol(m)})")
        for text in r["interventions"]:
            kind, s = intervention_symbol(pc, text)
            L.append(f"({INTERVENTION_RELATION[kind]} {g} {w} {s})")
    L.append("")
    return "\n".join(L)


def _fmt(x: float) -> str:
    return f"{x:.2f}"


def build_pathways_metta(pc: dict, pw: dict, tiers: Optional[dict[str, float]] = None) -> str:
    tiers = tier_table() if tiers is None else tiers
    meta = pw["metadata"]
    src = meta["source"]
    L: list[str] = []
    _header(L, "atlas_pathways.metta: LinAge2 mechanisms -> pathways, and the signed links of atlas workstream A", [
        "",
        f"Mapping: {src['repository']} @ {src['commit']}, {src['path']} (retrieved {src['retrieved']}, {src['url']}),",
        "  the ALIS team's reviewed table: LinAge2 mechanism categories -> pathway terms -> GO / Reactome ids, rated",
        "  High or Medium (Low and no-match rows already dropped there). Read as data, never executed.",
        "  Snapshot with attribution: data/atlas/pathways.json.",
        f"Naming rule (shared with workstream B): {meta['naming_rule']}",
        "",
        "Signed links (Effect + EffectSource on the next line, contract format). Pathway -> Mechanism and",
        "Mechanism -> Disease, for the mechanisms of every PC row and their pathways: first those of the rows that",
        "list a cardiovascular disease (2026-11-29), then, after the marker line below, the links of the other risk",
        "areas (2026-12-06; every pair of a mechanism and a risk area that a PC row co-lists was decided). Each sign",
        "has a PubMed source; pathways.json keeps the PMID, DOI and a quote of the stated direction (verbatim and",
        "checked against the PubMed record for the links of 2026-12-06). A link whose direction is mixed,",
        "context-dependent, reverse, definitional, confounded or contradicted by a randomized trial has NO Effect:",
        "pathways.json (refused_links) gives the reason; the cardiovascular ones are also listed at the end of this file.",
        "  confidence = (evidence-confidence <EvidenceCategory>) of epistemic_calibration.metta, by the kind of source:",
        "    a review -> MechanisticReview, a meta-analysis of cohorts or one prospective cohort -> Epidemiological,",
        "    one RCT -> SingleHumanTrial.",
        "  strength   = evidence_calibration.metta's effect->strength rule on a cited PER-UNIT hazard ratio or relative",
        "    risk (the input the rule is documented for), else that rule's floor (0.50): a stated direction with no",
        "    magnitude, or a cited size the rule is not defined for (a yes/no exposure, an extreme-category or treatment",
        "    contrast, an odds ratio).",
        "Load after atlas_linage2_pc.metta. Own stack only; never in _INFERENCE_STACK or another existing stack.",
    ])
    L.append(";; ── types ──")
    L.append("(: MappingRating Type)")
    L.append("(: MappingHigh MappingRating)")
    L.append("(: MappingMedium MappingRating)")
    L.append("(: MechanismPathway (-> LinAge2Mechanism Pathway MappingRating Atom))")
    L.append("(: PathwayReactome (-> Pathway String Atom))")
    L.append("(: PathwayGO (-> Pathway String Atom))")
    L.append("(: PathwayText (-> Pathway String Atom))")
    L.append("")

    rating = {"High": "MappingHigh", "Medium": "MappingMedium"}
    pathways: dict[str, dict] = {}
    edges: list[tuple[str, str, str]] = []
    for mech_term in sorted(pw["mapping"]):
        for row in pw["mapping"][mech_term]:
            p = pathway_symbol(row["pathway"])
            prev = pathways.setdefault(p, row)
            if prev is not row and (prev["go_ids"], prev["reactome_id"]) != (row["go_ids"], row["reactome_id"]):
                raise ValueError(f"pathway {row['pathway']!r} is mapped to different ids under different mechanisms")
            if row["confidence"] not in rating:
                raise ValueError(f"mapping rating {row['confidence']!r} is not High or Medium")
            edges.append((mech_symbol(mech_term), p, rating[row["confidence"]]))

    L.append(";; ── pathways: the term's text, its Reactome pathway (when one matched) and its GO biological processes ──")
    for p in sorted(pathways):
        row = pathways[p]
        L.append(f"(: {sym(p)} Pathway)")
        L.append(f"(PathwayText {p} {mstr(row['pathway'])})")
        if row.get("reactome_id"):
            L.append(f"(PathwayReactome {p} {mstr(row['reactome_id'])})")
        for go in row.get("go_ids", []):
            L.append(f"(PathwayGO {p} {mstr(go)})")
    L.append("")
    L.append(";; ── mechanism -> pathway (ALIS mapping rating) ──")
    for m, p, r in edges:
        L.append(f"(MechanismPathway {sym(m)} {p} {r})")
    L.append("")

    L.append(";; ── term/id caveats (pathways.json term_id_warnings): the sign below is for the TERM ──")
    for w in pw.get("term_id_warnings", []):
        L.append(f";; {w['pathway']}: {w['warning']}")
    L.append("")

    L.append(";; ── signed links ──")
    marked = False
    for link in pw["signed_links"]:
        cat = link["evidence_category"]
        if cat not in tiers:
            raise ValueError(f"evidence category {cat!r} is not in the tier table")
        if link.get("added"):
            # a link of the per-area build: its tier follows its kind of source, and its quote was checked against PubMed
            if SOURCE_TIER.get(link["source_kind"]) != cat:
                raise ValueError(f"{link['from']} -> {link['to']}: a {link['source_kind']} does not give tier {cat}")
            if not (link.get("verified") or {}).get("ok"):
                raise ValueError(f"{link['from']} -> {link['to']}: PMID {link['pmid']} is not verified against PubMed "
                                 f"(scripts/atlas/build_risk_layers.py verify)")
            if not marked:
                marked = True
                L.append(";; ── signed links of the other risk areas (2026-12-06) ──")
        elif marked:
            raise ValueError("a cardiovascular-scope link follows a per-area link: keep the original links first")
        c = tiers[cat]
        s = link_strength(link)
        if not (0.0 < c < 1.0) or not (0.0 < s < 1.0):
            raise ValueError(f"{link['from']} -> {link['to']}: truth value ({s}, {c}) is not strictly inside (0, 1)")
        if link["sign"] not in SIGNS or link["source_kind"] not in SOURCE_KINDS:
            raise ValueError(f"{link['from']} -> {link['to']}: bad sign or source kind")
        L.append(f";; {link['from_term']} -> {link['to_term']}: {link['citation']}")
        L.append(f"(Effect {sym(link['from'])} {sym(link['to'])} {link['sign']} (stv {_fmt(s)} {_fmt(c)}))")
        L.append(f"(EffectSource {link['from']} {link['to']} {link['source_kind']} "
                 f"{mstr('PMID:' + link['pmid'])} {cat})")
    L.append("")
    L.append(";; ── refused (no Effect): direction mixed, context-dependent, definitional, or not established ──")
    later = [r for r in pw["refused_links"] if r.get("added")]
    for r in pw["refused_links"]:
        if r.get("added"):
            continue
        L.append(f";; {r['from']} -> {r['to']}: {r['reason_short']}")
        for d in r.get("dead_end", []):
            L.append(f";;   dead end: {d} reaches no disease")
    if later:
        # kept out of the loaded text (PeTTa's memory at load grows with the text it parses): the reasons are in the snapshot
        L.append(f";; and {len(later)} pairs of the other risk areas (2026-12-06): data/atlas/pathways.json, refused_links")
    L.append("")
    return "\n".join(L)


def build() -> dict[Path, str]:
    pc, pw = load_snapshots()
    return {PC_METTA: build_pc_metta(pc), PATHWAYS_METTA: build_pathways_metta(pc, pw)}


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    ap.add_argument("--check", action="store_true", help="exit 1 if a generated file differs from a fresh build")
    sp = sub.add_parser("snapshot", help="refresh the ALIS-derived JSON sections from downloaded ALIS files")
    sp.add_argument("--pc-chunks", type=Path, required=True)
    sp.add_argument("--pathway-mapping", type=Path, required=True)
    sp.add_argument("--retrieved", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "snapshot":
        snapshot(args.pc_chunks, args.pathway_mapping, args.retrieved)
        return 0
    out = build()
    if args.check:
        stale = [p.name for p, text in out.items() if not p.exists() or p.read_text(encoding="utf-8") != text]
        if stale:
            print("stale: " + ", ".join(stale), file=sys.stderr)
            return 1
        return 0
    for p, text in out.items():
        p.write_text(text, encoding="utf-8")
        print(f"wrote {p.relative_to(REPO)} ({text.count(chr(10))} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

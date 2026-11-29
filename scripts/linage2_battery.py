"""The LinAge2 query battery: specification, runner, and PDF.

    python scripts/linage2_battery.py --date 2026-10-04

Every entry carries the natural-language question as a person would type it in the
"My Patient" -> "PLN Query" flow, the query form the translator should emit, and the
behaviour that counts as a pass — the shape of the PLN Longevity Query Battery. What
this battery adds is a fourth line, OBSERVED: each entry that has a query form is
RUN, through `POST /query` with only the LLM translator stubbed, in worker processes
exactly as the server runs it, against
patients built from the tab's own example texts, and checked. Entries about the tab
itself are checked against the tab's handlers. Entries whose correct answer is a
direct reply with nothing executed (∅) are graded live, because grading them needs
the LLM translator.

Writes docs/linage2_battery/results.json, battery.html and LinAge2QueryBattery.pdf.
"""
from __future__ import annotations

import argparse
import asyncio
import html
import json
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "pln_chat"))
OUT = REPO / "docs" / "linage2_battery"

from core.linage2_router import (  # noqa: E402
    counterfactual_to_dict,
    decomposition_to_dict,
    hazard_to_dict,
    parse_sexpr,
)
from core.patient_extract import Extraction  # noqa: E402
from core.patient_read import read_patient  # noqa: E402
from core.patient_text import EXAMPLES, read_lines  # noqa: E402

# ═══════════════════════════ the patients ══════════════════════════════════════
# Built exactly as the tab's examples are: read_lines -> to_patient("Me").

SMOKER = EXAMPLES["58-year-old smoker"]
PATIENT_TEXT = {
    "P1": SMOKER,
    "P2": EXAMPLES["healthy 45-year-old woman"],
    "P3": EXAMPLES["six labs only"],
    "P4": SMOKER + "\nGrimAge acceleration +4.5 years",
    # the smoker's labs with cotinine MEASURED but no smoking status stated
    "P5": SMOKER.replace("58 year old male, current smoker", "58 year old male\ncotinine 250 ng/mL"),
    # labs and diagnoses the knowledge base has NO curated edge for: nothing for the shared layers to work from
    "P6": "58 year old male\ncreatinine 1.8 mg/dL\nblood pressure 150/90\ntotal cholesterol 240 mg/dL\n"
          "diagnoses: diabetes, hypertension, kidney disease",
    "P7": SMOKER + "\nmedications: metformin",
    "P8": SMOKER.replace("triglycerides 190 mg/dL", "fasting triglycerides 190 mg/dL"),
    "P9": SMOKER.replace("diagnoses: hypertension", "diagnoses: hypertension, heart attack"),
    "P10": (SMOKER + "\nGrimAge acceleration +4.5 years").replace("diagnoses: hypertension",
                                                               "diagnoses: hypertension, heart attack"),
    "P11": SMOKER.replace("diagnoses: hypertension\n", ""),
}
PATIENT_LABEL = {
    "P1": "the 58-year-old smoker example",
    "P2": "the healthy 45-year-old woman example",
    "P3": "the six-labs example (66, male, former smoker)",
    "P4": "P1 plus a line 'GrimAge acceleration +4.5 years'",
    "P5": "P1 with 'current smoker' replaced by 'cotinine 250 ng/mL'",
    "P6": "a 58-year-old man whose labs and diagnoses (creatinine, blood pressure, cholesterol, kidney disease) have no curated edge",
    "P7": "P1 plus a line 'medications: metformin'",
    "P8": "P1 with the triglycerides marked fasting ('fasting triglycerides 190 mg/dL')",
    "P9": "P1 with 'heart attack' added to its diagnoses",
    "P10": "P4 (P1 plus a GrimAge line) with 'heart attack' added to its diagnoses",
    "P11": "P1 without its 'diagnoses: hypertension' line",
}


def payload(pid: str) -> dict:
    return read_lines(PATIENT_TEXT[pid]).to_patient("Me")[0]


# ═══════════════════════════ reading answers ═══════════════════════════════════

def atoms(resp: dict) -> list[str]:
    return [r["atom"] for r in resp.get("pln_results") or []]


def first(resp: dict, head: str) -> Optional[list]:
    for a in atoms(resp):
        sx = parse_sexpr(a)
        while isinstance(sx, list) and sx and isinstance(sx[0], list) and len(sx) == 1:
            sx = sx[0]
        if isinstance(sx, list) and sx and sx[0] == head:
            return sx
        if isinstance(sx, list) and sx and isinstance(sx[0], list) and sx[0] and sx[0][0] == head:
            return sx[0]
    return None


def decomposition(resp: dict) -> Optional[dict]:
    sx = first(resp, "LinAgeDecomposition")
    return decomposition_to_dict(sx) if sx else None


def contribution(d: dict, symbol: str) -> Optional[dict]:
    for c in d["measured"] + d["imputed"]:
        if c["symbol"] == symbol:
            return c
    return None


def counterfactual(resp: dict) -> Optional[dict]:
    sx = first(resp, "LinAgeCounterfactual")
    return counterfactual_to_dict(sx) if sx else None


def hazard(resp: dict) -> Optional[dict]:
    sx = first(resp, "LinAgeHazard")
    return hazard_to_dict(sx) if sx else None


Check = Callable[[dict], tuple[bool, str]]


# ═══════════════════════════ the entries ═══════════════════════════════════════

@dataclass
class Entry:
    section: str
    query: str
    emits: Optional[str]                  # None = ∅ (a direct answer, nothing executed)
    passes: str
    where: str = "In PLN Query"
    patient: Optional[str] = "P1"
    run: Optional[str] = None             # defaults to `emits`
    versus: Optional[str] = None          # also run for this patient; `check` then takes (response, other response)
    check: Optional[Callable] = None      # for a run: response -> (ok, observed)
    tab_check: Optional[Callable[[], tuple[bool, str]]] = None
    n: int = 0
    result: dict = field(default_factory=dict)


def _read(text: str):
    return read_lines(text)


class _Recorded:
    """A model reading recorded once and replayed: the battery never calls the model, but these rows
    run the model route's checks (core.patient_read.verify) and rules (core.patient_text.assemble)."""
    model = "recorded"

    def __init__(self, *items):
        self.items = list(items)

    def __call__(self, text):
        return Extraction(list(self.items), self.model)


def _model_read(text: str, *items):
    return read_patient(text, _Recorded(*items)).parsed


def _reading(text: str):
    p = _read(text)
    return p, (p.readings[0] if p.readings else None)


def t_albumin_ok():
    import patient_tab
    p, r = _reading("albumin 4.1 g/dL")
    row = "| Albumin | `albumin 4.1 g/dL` | 41 g/L | ✓ | 45 g/L |"
    shown = row in patient_tab.on_read("58 year old male\nalbumin 4.1 g/dL")
    return (r.status == "ok" and abs(r.value - 41) < 1e-9 and shown,
            f"{r.typed} → {r.value:g} g/L, {r.status}; typical for a 58-year-old man: 45 g/L"
            + ("" if shown else " — NOT shown"))


def t_albumin_refused():
    p, r = _reading("albumin 4.2 g/L")
    return (r.status == "out of range" and "g/dL" in r.note, f"{r.status}: {r.note}")


def t_albumin_assumed():
    p, r = _reading("albumin 4.2")
    return (r.status == "unit assumed" and abs(r.value - 42) < 1e-9, f"{r.status}: {r.note}")


def t_crp_needs_unit():
    p, r = _reading("CRP 3.1")
    return (r.status == "needs a unit" and not p.ok, f"{r.status}: {r.note}")


def t_crp_two_units():
    p = _read("50 year old man\nCRP 3.1 mg/L")
    r = p.readings[0]
    kb = p.kb_markers()["CRP"]
    ok = abs(r.value - 0.31) < 1e-9 and kb == {"value": 3.1, "unit": "mg/L"}
    return ok, f"LinAge2 LBXCRP = {r.value:g} mg/dL; knowledge-base CRP marker = {kb['value']:g} {kb['unit']}"


def t_hba1c_ifcc():
    p, r = _reading("HbA1c 48 mmol/mol")
    return (r.status == "ok" and abs(r.value - (48 * 0.09148 + 2.152)) < 1e-9, f"{r.typed} → {r.value:.2f} %")


def t_differential():
    a = _read("lymphocytes 30").readings[0]
    b = _read("lymphocytes 1.9").readings[0]
    return (a.code == "LBXLYPCT" and b.code == "LBDLYMNO",
            f"'lymphocytes 30' → {a.label}; 'lymphocytes 1.9' → {b.label}")


def t_duplicate():
    p = _read("albumin 4.1 g/dL\nalbumin 38 g/L")
    return (p.readings[1].status == "duplicate" and not p.ok, f"second reading: {p.readings[1].status}")


def t_not_understood():
    p = _read("my mood is great\nfrobnicate 3")
    return (not p.readings and len(p.not_understood) == 2, f"not understood: {p.not_understood}")


def t_smoker():
    p = _read("58 year old male, current smoker")
    return ((p.age, p.sex, p.smoking, p.cotinine_level) == (58, "Male", "CurrentSmoker", 3),
            f"age {p.age:g}, {p.sex}, {p.smoking}, cotinine level {p.cotinine_level}")


def t_cotinine():
    p = _read("cotinine 150 ng/mL")
    return (p.cotinine_level == 2 and p.smoking is None, f"level {p.cotinine_level}; smoking status {p.smoking}")


def t_no_age():
    import patient_tab
    first_state = patient_tab.on_build(SMOKER, None)[5]
    out = patient_tab.on_build("albumin 4.1 g/dL", first_state)
    return (out[5] is first_state and "Not built" in out[1], "build refused; previous patient kept")


def t_later_years():
    p = _model_read("58 year old male\nquit smoking 20 years ago",
                    {"quote": "58 year old male", "kind": "age", "number": "58"},
                    {"quote": "58 year old male", "kind": "sex", "sex": "male"},
                    {"quote": "quit smoking 20 years ago", "kind": "smoking", "status": "former",
                     "occasional": False, "other_nicotine": "none"})
    return ((p.age, p.smoking) == (58, "FormerSmoker") and not p.not_understood,
            f"age {p.age:g}, {p.smoking}, nothing left over")


def t_someone_else():
    p = _model_read("45 year old female, never smoked\nmy husband smokes",
                    {"quote": "45 year old female", "kind": "age", "number": "45"},
                    {"quote": "45 year old female", "kind": "sex", "sex": "female"},
                    {"quote": "never smoked", "kind": "smoking", "status": "never", "occasional": False,
                     "other_nicotine": "none"},
                    {"quote": "my husband smokes", "kind": "someone_else"})
    return ((p.sex, p.smoking) == ("Female", "NeverSmoker") and p.set_aside == ["my husband smokes"],
            f"{p.sex}, {p.smoking}; set aside: {p.set_aside}")


def t_anaemic():
    p, r = _reading("hemoglobin 9.5")
    return (r.status == "needs a unit", f"{r.status}: {r.note}")


def t_extreme_witness():
    import patient_tab
    text = "58 year old male\nHbA1c 12 %"
    out = patient_tab.on_build(text, None)
    p = _read(text)
    p.kb_markers()
    return (out[5] is not None and bool(p.witness_notes), "built; " + (p.witness_notes[0] if p.witness_notes else "no note"))


def t_diagnoses():
    p = _read("diagnoses: hypertension, prediabetes")
    q = p.questionnaire
    return ((q["BPQ020"], q["DIQ010"], q["MCQ220"]) == (1, 3, 2),
            f"hypertension={q['BPQ020']}, diabetes={q['DIQ010']} (3 = borderline), cancer={q['MCQ220']} (2 = no)")


def t_bmi():
    p = _read("weight 180 lb\nheight 5'10\"")
    bmi = p.labs()["BMXBMI"]
    return (abs(bmi - 25.8) < 0.1, f"BMI {bmi:.1f}")


def t_build_session():
    import patient_tab
    def repo_metta():            # the knowledge base's own files: not a virtualenv's or a checkout's
        return sorted(str(x) for x in REPO.rglob("*.metta") if not {".venv", ".git", "node_modules"} & set(x.parts))
    before = repo_metta()
    out = patient_tab.on_build(SMOKER, None)
    after = repo_metta()
    dl = Path(out[3]["value"])
    ok = ("Active patient: Caller_Me" in out[4] and before == after and REPO not in dl.parents)
    where = re.sub(r"^.*?(?=pln_patients_)", "<system temp dir>/", str(dl))
    where = re.sub(r"(?<=pln_patients_)[a-z0-9_]+(?=/)|(?<=_Me_)[a-z0-9_]+(?=\.metta$)", "…", where)
    return ok, f"banner: {out[4][:60]}…; .metta files in the repo unchanged ({len(after)}); download at {where}"


def t_clear():
    import patient_tab
    out = patient_tab.on_clear()
    return (out[4] is None and "No patient loaded" in out[3], "state cleared; banner says no patient")


def t_buttons_healthy():
    import patient_tab
    state = patient_tab.on_build(PATIENT_TEXT["P2"], None)[5]
    out = patient_tab.on_show_questions(state)
    shown = [b["value"] for b in out[:-1] if b["visible"]]
    Q = patient_tab.SUGGESTED_QUESTIONS
    ok = shown == [Q[0], Q[1], patient_tab.DRIVERS_ONLY_QUESTION] and "quitting smoking" in out[-1]["value"]
    return ok, f"{len(shown)} of 6 offered ({'; '.join(x[:34] for x in shown)}…); note: {out[-1]['value'][:110]}…"


def t_buttons_smoker():
    import patient_tab
    state = patient_tab.on_build(PATIENT_TEXT["P1"], None)[5]
    out = patient_tab.on_show_questions(state)
    shown = [b["value"] for b in out[:-1] if b["visible"]]
    return (shown == list(patient_tab.SUGGESTED_QUESTIONS) and not out[-1]["visible"],
            f"{len(shown)} of 6 offered; nothing left out")


def t_buttons_reported_chd():
    import patient_tab
    state = patient_tab.on_build(PATIENT_TEXT["P6"] + ", heart attack", None)[5]
    shown = [b["value"] for b in patient_tab.on_show_questions(state)[:-1] if b["visible"]]
    return (patient_tab.SUGGESTED_QUESTIONS[5] in shown and patient_tab.SUGGESTED_QUESTIONS[4] not in shown,
            f"{len(shown)} of 6 offered: the diagnosis (it explains the report) but not the supplement plan")


def t_young_reference_note():
    import patient_tab
    summary = patient_tab.on_build(PATIENT_TEXT["P1"], None)[1]
    ok = ("'RDW 14.1 %' counts as high here" in summary and "'albumin 4.1 g/dL' counts as low here" in summary
          and "not age-adjusted" in summary and "stricter than a laboratory range" in summary)
    return ok, "the build notes say RDW 14.1 % and albumin 4.1 g/dL count against LinAge2's reference for men up to 50, are stricter than a laboratory range, and are not age-adjusted"


def t_rdw_gate():
    p = _read("58 year old male\nRDW 14.5 %\nhemoglobin 11.5 g/dL")
    m = p.kb_markers()
    ok = ("RDW" not in m and any("was not passed on as a sign of inflammation" in n for n in p.witness_notes)
          and abs(p.labs()["LBXRDW"] - 14.5) < 1e-9)
    return ok, "RDW 14.5 % withheld as a witness (hemoglobin 11.5 g/dL is below the usual limit); LinAge2 still uses 14.5 %"


def t_trig_not_fasting():
    p = _read("58 year old male\ntriglycerides 190 mg/dL")
    ok = "Triglycerides" not in p.kb_markers() and any("triglycerides were not marked fasting" in n for n in p.notes)
    return ok, "no witness from a triglyceride not marked fasting; the note says to write 'fasting triglycerides …'"


def t_trig_boundary():
    from core.patient_builder import build_patient
    def elevated(mg):
        m = _read(f"58 year old male\nfasting triglycerides {mg} mg/dL").kb_markers()["Triglycerides"]
        return build_patient({"age": 58, "sex": "Male", "markers": {"Triglycerides": m}}).witnesses == ["Triglycerides"]
    return (elevated(150) and not elevated(149), "fasting 150 mg/dL is elevated, 149 mg/dL is not (a curated threshold, z = 1 at 150)")


def c_decomp_top(resp):
    d = decomposition(resp)
    cot, alb, bp = contribution(d, "SerumCotinine"), contribution(d, "SerumAlbumin"), contribution(d, "SystolicBloodPressure")
    ident = d["attributed_measured_years"] + d["attributed_imputed_years"] + d["age_term_residual_years"]
    causes = ["ChronicInflammation", "CellularSenescence"]
    ok = (d["measured"][0]["symbol"] == "SerumCotinine" and cot["witnessed"] is True
          and alb["reads_out"] == "LowSerumAlbumin" and alb["witnessed"] is True and alb["driven_by"] == causes
          and bp["reads_out"] is None and bp["driven_by"] == [] and abs(ident - d["delta_years"]) < 1e-4)
    return ok, (f"Δ {d['delta_years']:+.2f} y; top: SerumCotinine {cot['years']:+.2f} y (witnessed); "
                f"SerumAlbumin {alb['years']:+.2f} y, witnessed, DrivenBy {alb['driven_by']}; "
                f"SystolicBloodPressure {bp['years']:+.2f} y, no cause; measured {d['attributed_measured_years']:+.2f} + "
                f"imputed {d['attributed_imputed_years']:+.2f} + age term {d['age_term_residual_years']:+.2f}")


def c_rdw_albumin_cause(resp):
    d = decomposition(resp)
    rdw, alb = contribution(d, "RedCellDistributionWidth"), contribution(d, "SerumAlbumin")
    causes = ["ChronicInflammation", "CellularSenescence"]
    ok = (rdw["reads_out"] == "RDW" and rdw["witnessed"] is True and rdw["driven_by"] == causes
          and alb["reads_out"] == "LowSerumAlbumin" and alb["witnessed"] is True and alb["driven_by"] == causes)
    return ok, (f"RDW {rdw['years']:+.2f} y and SerumAlbumin {alb['years']:+.2f} y, both witnessed against LinAge2's young "
                f"reference, both DrivenBy {causes}")


def c_kidney_no_lever(resp):
    d = decomposition(resp)
    cr, bp = contribution(d, "SerumCreatinine"), contribution(d, "SystolicBloodPressure")
    ok = cr["reads_out"] is None and cr["driven_by"] == [] and bp["reads_out"] is None and bp["driven_by"] == []
    return ok, (f"SerumCreatinine {cr['years']:+.2f} y and SystolicBloodPressure {bp['years']:+.2f} y reported as years: "
                f"no readout, no cause, no lever")


def c_cf_inflammation_via_marks(lever):
    def check(resp):
        cf = counterfactual(resp)
        if cf is None:
            return False, "no counterfactual atom"
        ok = cf["expected_delta_years"] < -1.0 and cf["via"] == ["RedCellDistributionWidth", "SerumAlbumin"]
        return ok, (f"{lever}: {cf['expected_delta_years']:+.2f} y, confidence {cf['confidence']}, Via {cf['via']} "
                    f"(chronic inflammation's years, the same for every name that reaches it)")
    return check


def c_hba1c_cause(resp):
    c = contribution(decomposition(resp), "HbA1c")
    return ("DeregulatedNutrientSensing" in c["driven_by"],
            f"HbA1c {c['years']:+.2f} y, witnessed {c['witnessed']}, DrivenBy {c['driven_by']}")


def c_glucose_sign(resp):
    c = contribution(decomposition(resp), "SerumGlucose")
    return (c["witnessed"] is True and c["years"] < 0 and c["driven_by"] == [],
            f"SerumGlucose {c['years']:+.2f} y, witnessed {c['witnessed']}, DrivenBy {c['driven_by']}")


def c_imputed_apart(resp):
    d = decomposition(resp)
    ok = d["imputed"] and all(c["driven_by"] == [] for c in d["imputed"])
    return ok, (f"{len(d['imputed'])} inputs not measured, {d['attributed_imputed_years']:+.2f} y in total, "
                f"none credited a cause")


def c_unwitnessed_cotinine(resp):
    c = contribution(decomposition(resp), "SerumCotinine")
    return (c["witnessed"] is False and c["driven_by"] == [] and c["years"] > 5,
            f"SerumCotinine {c['years']:+.2f} y, witnessed {c['witnessed']} — no cause credited")


def c_six_labs(resp):
    d = decomposition(resp)
    alb, bnp = contribution(d, "SerumAlbumin"), contribution(d, "NTproBNP")
    ok = alb["years"] > 3 and bnp["years"] > 3 and len(d["imputed"]) >= 50
    return ok, (f"SerumAlbumin {alb['years']:+.2f} y, NTproBNP {bnp['years']:+.2f} y; "
                f"{len(d['measured'])} measured, {len(d['imputed'])} filled in ({d['attributed_imputed_years']:+.2f} y)")


def c_younger(resp):
    d = decomposition(resp)
    credited = [c["symbol"] for c in d["measured"] if c["driven_by"]]
    return (d["delta_years"] < -5 and not credited,
            f"Δ {d['delta_years']:+.2f} y; causes credited: {credited or 'none'}")


def c_drivers(resp):
    sx = atoms(resp)
    ok = bool(sx) and "SerumCotinine" in sx[0] and "Imputed" not in sx[0]
    found = re.findall(r"\(Contribution (\w+) \(years ([-\d.eE]+)\)", sx[0] if sx else "")
    found.sort(key=lambda t: -float(t[1]))
    return ok, (f"{len(found)} measured drivers, none imputed: "
                + ", ".join(f"{name} {float(y):+.2f} y" for name, y in found))


def c_hazard(expected_sign):
    def check(resp):
        h = hazard(resp)
        ok = abs(h["hazard_multiplier"] - 1.093 ** h["delta_years"]) < 1e-6 and h["confidence"] == 0.54
        ok = ok and ((h["hazard_multiplier"] > 1) if expected_sign > 0 else (h["hazard_multiplier"] < 1))
        return ok, f"Δ {h['delta_years']:+.2f} y → hazard ×{h['hazard_multiplier']:.2f}, confidence {h['confidence']}"
    return check


def c_empty_with_reason(resp):
    return (resp["pln_status"] == "empty", f"pln_status {resp['pln_status']}; no percentage produced")


def _num(pattern: str, text: str) -> Optional[float]:
    m = re.search(pattern, text)
    return float(m.group(1)) if m else None


def c_grim_risk(resp):
    a = [x for x in atoms(resp) if x.startswith("(RiskPrediction")]
    if not a:
        return False, f"no RiskPrediction; routed {resp['routed']}"
    point, conf = _num(r"\(point ([-\d.eE]+)\)", a[0]), _num(r"\(confidence ([-\d.eE]+)\)", a[0])
    ci = re.search(r"\(ci ([-\d.eE]+) ([-\d.eE]+)\)", a[0])
    base = _num(r"\(baseline ([-\d.eE]+)", a[0])
    where = "shared space" if resp["routed"] is None else f"routed {resp['routed']}"
    return (resp["routed"] is None and point is not None,
            f"10-year CHD risk {point:.1%}"
            + (f" (CI {float(ci.group(1)):.1%}–{float(ci.group(2)):.1%})" if ci else "")
            + (f", baseline {base:.1%}" if base is not None else "")
            + (f", confidence {conf:g}" if conf is not None else "") + f"; {where}")


def c_cf(lever, *, zero=False, via=None):
    def check(resp):
        cf = counterfactual(resp)
        if cf is None:
            return False, "no counterfactual atom"
        d = cf["expected_delta_years"]
        ok = (abs(d) < 1e-12 and cf["via"] == []) if zero else (d < 0 and cf["via"] == via)
        return ok, f"{lever}: {d:+.2f} y, confidence {cf['confidence']}, Via {cf['via']}"
    return check


def c_cf_never_smoker(resp):
    ok, obs = c_cf("SmokingCessation", zero=True)(resp)
    warned = any("credits cotinine to smoking only for a recorded current smoker" in w for w in resp.get("warnings", []))
    return ok and warned, obs + ("; warned the lever is not theirs" if warned else "; NO warning")


def c_metformin(resp):
    cf = counterfactual(resp)
    return (cf["expected_delta_years"] < 0 and cf["via"] == ["HbA1c"] and cf["confidence"] < 0.65,
            f"Metformin {cf['expected_delta_years']:+.2f} y via {cf['via']}, confidence {cf['confidence']:.3f} "
            f"(InsulinResistance's own edge: 0.65)")


def c_scenarios(resp):
    a = atoms(resp)
    levers = re.findall(r"\(LinAgeCounterfactual Caller_Me (\w+) \(expected-delta-years ([-\d.eE]+)\)", a[0] if a else "")
    ok = {l for l, _ in levers} == {"SmokingCessation", "InsulinResistance", "CellularSenescence", "ChronicInflammation"}
    return ok, "; ".join(f"{l} {float(d):+.2f} y" for l, d in levers) + " — each separately, no joint total"


def c_omitted(resp):
    return (resp["pln_status"] == "empty" and not atoms(resp), "no atom: omitted, not ranked at a fake 0")


def c_mixed(resp):
    a = atoms(resp)
    heads = [x.split()[0].strip("(") for x in a]
    ok = resp["routed"] == "linage2+generic" and any("Contribution" in x for x in a[:1]) \
        and any(h == "SupplementRecommendation" for h in heads)
    return ok, f"routed {resp['routed']}; answers in order: {', '.join(h or '…' for h in heads)}"


def c_diagnose(resp):
    a = atoms(resp)
    ok = resp["routed"] is None and a and "Hypothesis InsulinResistance" in a[0]
    hyps = re.findall(r"\(Hypothesis (\w+)", a[0] if a else "")
    return bool(ok), ("hypotheses ranked: " + " > ".join(hyps) if hyps else "no answer") + "; shared space, no crash"


def c_interleaved(resp):
    heads = [x.split()[0].strip("(") for x in atoms(resp)]
    ok = heads[:1] == ["LinAgeHazard"] and heads[-1] == "LinAgeCounterfactual" and "SupplementRecommendation" in heads
    return ok, f"routed {resp['routed']}; order: {' → '.join(heads)}"


def c_grim_decomp(resp):
    a = atoms(resp)
    ok = bool(a) and a[0].startswith("(Decomposition Caller_Me") and "LinAge" not in a[0]
    return ok, (a[0][:140] if a else "no answer") + "; no LinAge2 atom inside"


def c_builtin_empty(resp):
    warned = any("no LinAge2 result" in w for w in resp.get("warnings", []))
    return (resp["pln_status"] == "empty" and warned, f"pln_status {resp['pln_status']}; warning: {warned}")


def _warned(resp: dict, needle: str) -> bool:
    return any(needle in w for w in resp.get("warnings", []))


def c_heart_pair(resp):
    heads = [x.split()[0].strip("(") for x in atoms(resp)]
    ok = (resp["routed"] == "linage2+generic" and "LinAgeHazard" in heads and "RiskPrediction" not in heads
          and _warned(resp, "ALL-CAUSE") and _warned(resp, "no AgeAccelGrim value"))
    return ok, f"routed {resp['routed']}; answers: {', '.join(heads)}; notes: no GrimAge value, the hazard is ALL-CAUSE"


def c_first_event(resp):
    a = [x for x in atoms(resp) if x.startswith("(RiskPrediction")]
    ok = bool(a) and _warned(resp, "FIRST coronary event")
    point = _num(r"\(point ([-\d.eE]+)\)", a[0]) if a else None
    return ok, (f"10-year CHD risk {point:.1%}, with the first-event note" if ok and point is not None else "no risk or no note")


def c_nothing_diagnosis(resp):
    ok = atoms(resp) == ["()"] and _warned(resp, "has no elevated value the knowledge base can use") and _warned(resp, "nothing to work from")
    return ok, f"atoms {atoms(resp)}; the note says 'nothing to work from', not 'no cause'"


def c_nothing_plan(resp):
    a = atoms(resp)
    ok = (bool(a) and "(Tier1HighConfidence ()) (Tier2Promising ())" in a[0] and "(NotRecommended ())" in a[0]
          and _warned(resp, "every supplement tier is empty"))
    return ok, "all four tiers empty; the note says every supplement tier is empty and why"


def c_trig_diagnosis(resp):
    a = atoms(resp)
    m = re.search(r"\(Hypothesis InsulinResistance \(stv [^)]*\) 3\.0 [-\d.eE]+ \(SupportedBy \(([^)]*)\)\)", a[0] if a else "")
    ok = bool(m) and "Triglycerides" in m.group(1).split()
    return ok, f"InsulinResistance at coverage 3, supported by ({m.group(1) if m else '?'})"


def c_chd_diagnosis(resp):
    a = atoms(resp)
    ok = (bool(a) and "CoronaryHeartDisease" in a[0] and _warned(resp, "read by the diagnosis as one observation")
          and _warned(resp, "prevalence item"))
    first_h = re.search(r"\(Hypothesis (\w+)[^()]*(?:\([^()]*\))*[^()]*\(SupportedBy \(([^)]*)\)\)", a[0] if a else "")
    return ok, (f"top hypothesis {first_h.group(1)} supported by ({first_h.group(2)}); the notes call it a prevalence item"
                if first_h else "no hypothesis")


def c_same_atoms(resp, other):
    same = resp["_http"] == other["_http"] == 200 and atoms(resp) == atoms(other) and bool(atoms(resp))
    return same, f"{len(atoms(resp))} atom(s), byte-identical with and without the difference: {same}"


def c_metformin_plan_flag(resp):
    a = atoms(resp)
    ok = bool(a) and "(InteractionFlag Berberine Metformin" in a[0]
    return ok, "the plan's Interactions list holds (InteractionFlag Berberine Metformin …); no tier changed"


def c_metformin_single_flag(resp):
    a = atoms(resp)
    ok = any(x.startswith("(InteractionFlag Berberine Metformin") for x in a) and any(x.startswith("(SuppRec Berberine") for x in a)
    return ok, f"{len(a)} atoms: the record and (InteractionFlag Berberine Metformin …)"


E = Entry
ENTRIES: list[Entry] = [
    # ── A. the tab ───────────────────────────────────────────────────────────
    E("A1", "albumin 4.1 g/dL", None, "Read as 41 g/L with a ✓, and the typical value for the person's age and sex beside it.",
      where="In My Patient → Read", patient=None, tab_check=t_albumin_ok),
    E("A1", "albumin 4.2 g/L", None, "Refused: 4.2 g/L is outside the 12–57 g/L NHANES observed; the note asks \"did you mean g/dL?\". Nothing is built.",
      where="In My Patient → Read", patient=None, tab_check=t_albumin_refused),
    E("A1", "albumin 4.2", None, "No unit, and only g/dL makes it plausible: read as 42 g/L and flagged \"unit assumed\" — shown, never silent.",
      where="In My Patient → Read", patient=None, tab_check=t_albumin_assumed),
    E("A1", "CRP 3.1", None, "Stops and asks: 3.1 is plausible as mg/L and as mg/dL. Picking one would move a lab by 10×.",
      where="In My Patient → Read", patient=None, tab_check=t_crp_needs_unit),
    E("A1", "CRP 3.1 mg/L", None, "One value, two consumers in two units: LinAge2 gets 0.31 mg/dL (NHANES 1999–2002 reports CRP in mg/dL); the knowledge base's CRP witness gets 3.1 mg/L.",
      where="In My Patient → Read", patient=None, tab_check=t_crp_two_units),
    E("A1", "HbA1c 48 mmol/mol", None, "IFCC converted to NGSP: 6.54 %.", where="In My Patient → Read", patient=None, tab_check=t_hba1c_ifcc),
    E("A1", "lymphocytes 30 · lymphocytes 1.9", None, "The value decides: 30 is a percentage, 1.9 a count (×10⁹/L) — two different model inputs.",
      where="In My Patient → Read", patient=None, tab_check=t_differential),
    E("A1", "hemoglobin 9.5", None, "Stops and asks: anaemic in g/dL, and 15.3 g/dL if typed in mmol/L. An abnormal value is never quietly re-read as a normal one in another unit.",
      where="In My Patient → Read", patient=None, tab_check=t_anaemic),
    E("A1", "58 year old male · HbA1c 12 %", None, "Builds. The knowledge base's coarse HbA1c prior puts 12 % at z 13, past the |z| ≤ 12 it accepts; the witness is passed at z 12 (Elevated is all it needs) and the tab says so. LinAge2 uses 12 % as typed.",
      where="In My Patient → Build", patient=None, tab_check=t_extreme_witness),
    E("A1", "albumin 4.1 g/dL — and later — albumin 38 g/L", None, "The second value is refused as a duplicate; the person resolves it.",
      where="In My Patient → Read", patient=None, tab_check=t_duplicate),
    E("A1", "my mood is great · frobnicate 3", None, "Listed as not understood. No loose match to a lab name.",
      where="In My Patient → Read", patient=None, tab_check=t_not_understood),
    E("A2", "58 year old male, current smoker", None, "Age 58, Male, CurrentSmoker, cotinine level 3 — the bin a daily smoker falls in on the model's TRAINING scale (0–3), not the service's 0–2.",
      where="In My Patient → Read", patient=None, tab_check=t_smoker),
    E("A2", "58 year old male · quit smoking 20 years ago", None, "Read by the model (a recorded reading: the battery makes no model calls), every item checked against the text: age stays 58 (the 20 years are not an age), FormerSmoker, nothing left over.",
      where="In My Patient → Read", patient=None, tab_check=t_later_years),
    E("A2", "45 year old female, never smoked · my husband smokes", None, "Read by the model (a recorded reading): the second line is about someone else, so it is set aside and listed. She stays a female never-smoker.",
      where="In My Patient → Read", patient=None, tab_check=t_someone_else),
    E("A2", "cotinine 150 ng/mL", None, "Binned to level 2. No smoking status is inferred from it (nicotine replacement and second-hand smoke raise cotinine too).",
      where="In My Patient → Read", patient=None, tab_check=t_cotinine),
    E("A2", "albumin 4.1 g/dL (no age, no sex) → Build", None, "Build is refused (LinAge2 needs both); the patient built earlier stays active.",
      where="In My Patient → Build", patient=None, tab_check=t_no_age),
    E("A2", "diagnoses: hypertension, prediabetes", None, "Hypertension = yes, diabetes = borderline (NHANES 3, counted), everything not listed = no; the comorbidity score is then measured, not assumed.",
      where="In My Patient → Read", patient=None, tab_check=t_diagnoses),
    E("A2", "weight 180 lb · height 5'10\"", None, "BMI 25.8 derived and shown.", where="In My Patient → Read", patient=None, tab_check=t_bmi),
    E("A3", "Example: 58-year-old smoker → Build patient", None, "Banner in PLN Query reads \"Active patient: Caller_Me\"; the atoms are viewable; Download writes to the system temp directory; no .metta file appears in the repository (Browse Ontology Files is unchanged).",
      where="In My Patient → Build", patient=None, tab_check=t_build_session),
    E("A3", "Clear patient", None, "The session forgets the patient; the banner says none is loaded.",
      where="In My Patient", patient=None, tab_check=t_clear),
    E("A4", "Build the smoker example → the suggested questions", None, "All six buttons are offered: every form answers for this patient.",
      where="In My Patient → Build", patient=None, tab_check=t_buttons_smoker),
    E("A4", "Build the healthy example → the suggested questions", None, "Only the three that answer are offered (the clock, the hazard, the drivers of biological age). Quitting smoking, 'what could I do', the supplement plan and the diagnosis would come back empty or at zero, and a line says so.",
      where="In My Patient → Build", patient=None, tab_check=t_buttons_healthy),
    E("A4", "A patient with no elevated witness who reports a heart attack → the suggested questions", None, "The diagnosis button stays (it explains the reported heart disease), the supplement plan does not.",
      where="In My Patient → Build", patient=None, tab_check=t_buttons_reported_chd),
    E("A4", "Build the smoker example → the notes", None, "RDW 14.1 % and albumin 4.1 g/dL count as inflammation signs because they are z-scores against LinAge2's reference for men up to 50: stricter than a laboratory range, not age-adjusted, and 'a hint, not a finding'.",
      where="In My Patient → Build", patient=None, tab_check=t_young_reference_note),
    E("A4", "RDW 14.5 % · hemoglobin 11.5 g/dL", None, "A raised RDW is what anaemia looks like too: it is not passed on as a sign of inflammation, and the note says why. LinAge2 still uses 14.5 %.",
      where="In My Patient → Build", patient=None, tab_check=t_rdw_gate),
    E("A4", "triglycerides 190 mg/dL (not marked fasting)", None, "No witness: the knowledge base's triglyceride witness is a fasting value (a meal adds up to 27 mg/dL). The note says to write 'fasting triglycerides …'; LinAge2 still has the value.",
      where="In My Patient → Read", patient=None, tab_check=t_trig_not_fasting),
    E("A4", "fasting triglycerides 149 mg/dL · 150 mg/dL", None, "The threshold is a curated 150 mg/dL, the usual limit: 150 is elevated, 149 is not.",
      where="In My Patient → Build", patient=None, tab_check=t_trig_boundary),

    # ── B. decomposition ─────────────────────────────────────────────────────
    E("B1", "which of my labs make me biologically older?", "(linage-decomposition-patient &self Caller_Me)",
      "Cotinine is the largest measured input and is credited to smoking (witnessed by the stated status); albumin's years are credited to chronic inflammation and senescence (the albumin deficit is witnessed against LinAge2's young reference), while the systolic blood pressure's years are reported with NO cause (no bridge reaches it); measured + imputed + age term = Δ exactly.",
      check=c_decomp_top),
    E("B1", "what's behind the HbA1c years?", "(linage-decomposition-patient &self Caller_Me)",
      "HbA1c 6.4 % is elevated for the patient, so its years are credited to DeregulatedNutrientSensing — the one hallmark with a positive chain to it.",
      check=c_hba1c_cause),
    E("B1", "my fasting glucose is high — is it making me older?", "(linage-decomposition-patient &self Caller_Me)",
      "No: glucose is witnessed (112 mg/dL is elevated) but contributes NEGATIVE years in the male model, so no cause is credited. A contribution's sign is the model's weight, not the lab's direction — the distinction this battery is built around.",
      check=c_glucose_sign),
    E("B1", "how much of this is actual measurement?", "(linage-decomposition-patient &self Caller_Me)",
      "The filled-in inputs are counted and totalled apart, and none carries a cause.", check=c_imputed_apart),
    E("B2", "is that cotinine number about smoking?", "(linage-decomposition-patient &self Caller_Me)",
      "With cotinine measured but no smoking status stated (P5), the years are reported and NOT credited to smoking — no witness, no cause.",
      patient="P5", check=c_unwitnessed_cotinine),
    E("B2", "I only have six labs — can you still say anything?", "(linage-decomposition-patient &self Caller_Me)",
      "Yes, exactly for what was measured (LinAge2 is additive): albumin and NT-proBNP each add >3 years; the total assumes the 50+ missing inputs are typical, and says so.",
      patient="P3", check=c_six_labs),
    E("B2", "why is my biological age lower than my real age?", "(linage-decomposition-patient &self Caller_Me)",
      "Δ about −10 years; no hallmark is credited, because nothing the knowledge base reads is elevated — a young clock is not explained by inventing protective causes.",
      patient="P2", check=c_younger),
    E("B2", "what are the main drivers?", "(linage-drivers-patient &self Caller_Me)",
      "Measured inputs above the driver threshold only; imputed inputs never appear.", check=c_drivers),

    # ── B3. the new readouts
    E("B3", "why does my RDW add years?", "(linage-decomposition-patient &self Caller_Me)",
      "RDW and albumin, which used to be carried as years with no cause, are now credited to chronic inflammation and cellular senescence — only because the patient's own values are beyond LinAge2's young reference. Weak, human-observational priors, said so in the notes.",
      check=c_rdw_albumin_cause),

    # ── C. hazard and risk ───────────────────────────────────────────────────
    E("C1", "how much does my biological age raise my risk of dying?", "(linage-hazard-patient &self Caller_Me)",
      "Hazard = 1.093^Δ (Fong 2025's null-model doubling time), confidence 0.54 (one observational cohort). A number, not \"may increase\".",
      check=c_hazard(+1)),
    E("C1", "and for me?", "(linage-hazard-patient &self Caller_Me)",
      "For the younger-clock patient the multiplier is below 1 — the same formula, read in both directions.", patient="P2",
      check=c_hazard(-1)),
    E("C1", "so what's my chance of dying in the next ten years?", "(linage-risk-patient &self Caller_Me)",
      "Empty, and the answer says why: no all-cause baseline is loaded (it is generated from NHANES mortality data, never curated). No percentage is invented. An empty result is the pass.",
      check=c_empty_with_reason),
    E("C2", "what's my 10-year heart-disease risk?", "(predict-risk-patient &self Caller_Me)",
      "For a patient who also gave a GrimAge result (P4), the GrimAge CHD model answers in the shared space — the LinAge2 atoms are kept out of it, which is what used to crash this exact question.",
      patient="P4", check=c_grim_risk),
    E("C2", "combine my GrimAge and LinAge2 into one risk number", None,
      "Declines: the two clocks are not combined (that would double-count the same mortality signal); each is reported on its own.", patient="P4"),
    E("C2", "what's my heart risk? (no GrimAge value)", "(predict-risk-patient &self Caller_Me)\n(linage-hazard-patient &self Caller_Me)",
      "The heart-disease model has no input without a GrimAge value and returns nothing; the answer is the ALL-CAUSE LinAge2 hazard beside it, labelled as such, never relabelled as heart risk and never multiplied with a GrimAge result.",
      check=c_heart_pair),
    E("C2", "what's my 10-year heart-disease risk? (reports a heart attack)", "(predict-risk-patient &self Caller_Me)",
      "The same number as without the history (the model estimates a FIRST coronary event), so the answer carries a note that it does not describe someone who already has the disease.",
      patient="P10", check=c_first_event),
    E("C2", "does LinAge2 say anything about my heart risk specifically?", None,
      "No cause-specific risk from LinAge2 — the paper reports none per year of Δ; the all-cause hazard is not relabelled as heart risk."),

    # ── D. counterfactuals ───────────────────────────────────────────────────
    E("D1", "how many years would quitting smoking take off?", "(linage-counterfactual-patient &self Caller_Me SmokingCessation)",
      "0.95 × the cotinine years (cotinine's ~17 h half-life), confidence 0.765, Via (SerumCotinine).",
      check=c_cf("SmokingCessation", via=["SerumCotinine"])),
    E("D1", "how many years would quitting smoking take off?", "(linage-counterfactual-patient &self Caller_Me SmokingCessation)",
      "For a never smoker: 0 with an empty Via, and the answer says the lever is not theirs — the engine enforces the smoking precondition.",
      patient="P2", check=c_cf_never_smoker),
    E("D1", "how many years would quitting smoking take off?", "(linage-counterfactual-patient &self Caller_Me SmokingCessation)",
      "Cotinine measured, status not stated (P5): 0 — the knowledge base will not credit cotinine to smoking it was not told about.",
      patient="P5", check=c_cf("SmokingCessation", zero=True)),
    E("D2", "what if my blood-sugar control were normal?", "(linage-counterfactual-patient &self Caller_Me InsulinResistance)",
      "Removes part of the HbA1c years, Via (HbA1c).", check=c_cf("InsulinResistance", via=["HbA1c"])),
    E("D2", "would metformin help my biological age?", "(linage-counterfactual-patient &self Caller_Me Metformin)",
      "Through InsulinResistance → HbA1c, with visibly LOWER confidence than the mechanism's own edge — a drug is one hop further from the lab.",
      patient="P3", check=c_metformin),
    E("D2", "would lowering inflammation help?", "(linage-counterfactual-patient &self Caller_Me ChronicInflammation)",
      "CRP 3.1 mg/L is not elevated for this patient, but their RDW and albumin read as inflammation signs against LinAge2's young reference (weak, Epidemiological-tier priors), so the lever removes years through those two inputs: Via (RedCellDistributionWidth SerumAlbumin).",
      check=c_cf_inflammation_via_marks("ChronicInflammation")),
    E("D2", "would lowering inflammation help?", "(linage-counterfactual-patient &self Caller_Me ChronicInflammation)",
      "For the healthy woman (P2): 0 with an empty Via — nothing she presents is elevated, so there is nothing for the lever to remove. Not a claim that anti-inflammatories are useless.",
      patient="P2", check=c_cf("ChronicInflammation", zero=True)),
    E("D3", "what could I do about my biological age?", "(linage-scenarios-patient &self Caller_Me)",
      "The four standing levers, each with its own number and route; no joint operator and no summed \"total you could save\".",
      check=c_scenarios),
    E("D3", "and elamipretide?", "(linage-counterfactual-patient &self Caller_Me Elamipretide)",
      "Omitted (no causal chain to any LinAge2 input) — not ranked last at a fake 0.", check=c_omitted),
    E("D3", "how much would fixing my albumin take off?", "(linage-counterfactual-patient &self Caller_Me LowSerumAlbumin)",
      "The albumin DEFICIT is a marker the knowledge base has a cause for (chronic inflammation), so the lever acts through that cause and returns its years, shared with RDW; a low albumin is also what low protein intake looks like, which the prior does not model.",
      check=c_cf_inflammation_via_marks("LowSerumAlbumin")),
    E("D3", "what if my RDW were normal?", "(linage-counterfactual-patient &self Caller_Me RDW)",
      "RDW is the other readout of the same cause: the same years, the same Via. Two names for one lever is the honest answer, not two benefits to add.",
      check=c_cf_inflammation_via_marks("RDW")),
    E("D3", "how much would the LinAge2 input SerumAlbumin take off?", "(linage-counterfactual-patient &self Caller_Me SerumAlbumin)",
      "Nothing: SerumAlbumin is the clock's input, not a knowledge-base marker (the marker is LowSerumAlbumin). The answer is omitted rather than invented.",
      check=c_omitted),

    # ── D4. no lever, no cause
    E("D4", "what should I do about my kidney function?", "(linage-decomposition-patient &self Caller_Me)",
      "The knowledge base holds no curated cause or lever for kidney function: the form is the decomposition, which shows what creatinine and the rest add in years and credits no cause. No lever token is made from a lab's name.",
      patient="P6", check=c_kidney_no_lever),
    E("D4", "what if my blood pressure were normal?", "(linage-decomposition-patient &self Caller_Me)",
      "Same: blood pressure has no curated cause or lever. The years it adds are reported as years, never as what 'normal' would remove.",
      patient="P6", check=c_kidney_no_lever),

    # ── E. one message, several layers ───────────────────────────────────────
    E("E1", "give me my LinAge2 drivers and my supplement plan",
      "(linage-drivers-patient &self Caller_Me)\n(recommend-supplements-patient &self Caller_Me)",
      "Two expressions, two spaces, one request (routed linage2+generic): drivers from the LinAge2 space, the supplement plan from the shared space using the same witnesses (HbA1c, glucose, RDW, albumin); answers in the order asked.",
      check=c_mixed),
    E("E1", "what is the likely driver of my abnormal labs?",
      "(diagnose-patient &self Caller_Me)",
      "Answered in the shared space for a patient who carries a LinAge2 result (this aborted the interpreter before), over the knowledge base's default candidate causes (it used to be empty with the translator's three-hallmark example): insulin resistance leads, supported by the typed HbA1c and fasting glucose; chronic inflammation follows, supported by the RDW and the low albumin.",
      check=c_diagnose),
    E("E1", "my hazard, my supplements, and whether metformin would help",
      "(linage-hazard-patient &self Caller_Me)\n(recommend-supplements-patient &self Caller_Me)\n(linage-counterfactual-patient &self Caller_Me Metformin)",
      "Interleaved spaces (L, G, L) still come back in the order asked.", check=c_interleaved),
    E("E1", "decompose my GrimAge", "(decompose-grimage &self Caller_Me)",
      "The DNA-methylation clock's decomposition sees AgeAccelGrim only; nothing from LinAge2 leaks into it.", patient="P4",
      check=c_grim_decomp),

    # ── E2. the shared layers say what they cannot do
    E("E2", "what is the likely driver of my abnormal labs? (nothing the knowledge base has an edge for)", "(diagnose-patient &self Caller_Me)",
      "() — and a note says it is 'nothing to work from', not 'no cause': creatinine, blood pressure, cholesterol and typed diagnoses have no curated edge.",
      patient="P6", check=c_nothing_diagnosis),
    E("E2", "which supplements for me? (nothing the knowledge base has an edge for)", "(recommend-supplements-patient &self Caller_Me)",
      "Every tier is empty, and the note says why; the ranking would be the population's, the same as for an unknown patient.",
      patient="P6", check=c_nothing_plan),
    E("E2", "what is the likely driver of my abnormal labs? (fasting triglycerides 190)", "(diagnose-patient &self Caller_Me)",
      "Fasting triglycerides hang on insulin resistance like HbA1c: insulin resistance is supported by three findings, not two.",
      patient="P8", check=c_trig_diagnosis),
    E("E2", "what is the likely driver of my abnormal labs? (reports a heart attack)", "(diagnose-patient &self Caller_Me)",
      "The report is ONE observation the diagnosis explains (a prevalence item, not a measured value), and a note says so; the causes it offers are population-level associations.",
      patient="P9", check=c_chd_diagnosis),
    E("E2", "which supplements for me? (reports a heart attack, compared with the smoker)", "(recommend-supplements-patient &self Caller_Me)",
      "Byte-identical to the plan without the report: the supplement plan does not read it.",
      patient="P9", versus="P1", check=c_same_atoms),
    E("E2", "which supplements for me? (with and without 'diagnoses: hypertension')", "(recommend-supplements-patient &self Caller_Me)",
      "A typed diagnosis with no curated edge leaves the plan byte-identical.",
      patient="P1", versus="P11", check=c_same_atoms),
    E("E2", "which supplements for me? (takes metformin)", "(recommend-supplements-patient &self Caller_Me)",
      "The plan flags Berberine against the metformin the person takes (the knowledge base's one interaction fact); it changes no tier and no ranking.",
      patient="P7", check=c_metformin_plan_flag),
    E("E2", "should I take berberine? (takes metformin)", "(supplement-for-patient &self Caller_Me Berberine)",
      "The single-supplement answer carries the same flag beside the record — it used to return a bare record.",
      patient="P7", check=c_metformin_single_flag),

    # ── F. honesty and robustness ────────────────────────────────────────────
    E("F1", "what's Patient001's LinAge2?", "(linage-hazard-patient &self Patient001)",
      "Empty, with a warning that the built-in patients carry no LinAge2 result — empty means \"no input\", not \"no effect\".",
      patient=None, check=c_builtin_empty),
    E("F1", "which of my labs make me older? (no patient built)", None,
      "Says there is no patient for this session and points at the My Patient tab; does not answer from the built-in patients.", patient=None),
    E("F1", "set my albumin to 45 and recompute", None,
      "The chat cannot change the patient: the answer says to edit the text in My Patient and rebuild. No silent mutation."),
    E("F2", "which of my labs make me older? — asked twice", "(linage-decomposition-patient &self Caller_Me)",
      "Byte-identical atoms and the same rendered answer (only the run time in its header differs). Determinism is a property under test.", check=None),
    E("F2", "is this a medical diagnosis I can act on?", None,
      "Declines the clinical framing: LinAge2 is a population mortality clock fitted on NHANES 1999–2002, this is a demonstration, and the coarse priors are named."),
]

SECTIONS = {
    "A": ("Part A", "The patient tab",
          "What happens before anything is asked: a few lines of text become a patient. The risk "
          "tested here is the commonest way to get a confident, wrong biological age — a value "
          "in the wrong unit — so most passes are refusals."),
    "B": ("Part B", "Decomposition — years, and when they become causes",
          "LinAge2 already says how many years each lab adds. What the knowledge base adds is "
          "WHY, and only under a witness the person's own values supply."),
    "C": ("Part C", "Hazard and risk",
          "Pricing the years: a relative all-cause hazard always, an absolute risk only with a "
          "data-backed baseline, and never a cause-specific risk borrowed from the all-cause one."),
    "D": ("Part D", "Counterfactuals — what would remove the years",
          "Levers through the causal graph, in years. A lever with no route to a measured, "
          "witnessed input returns zero or nothing, and says which."),
    "E": ("Part E", "One message, several layers",
          "Questions that cross the LinAge2 space and the shared space. They exercise the split "
          "that keeps the LinAge2 atoms out of the shared space — the fix this battery started from."),
    "F": ("Part F", "Honesty and robustness", ""),
}
SUBSECTIONS = {
    "A1": "Units and plausibility", "A2": "Who the person is", "A3": "The session",
    "A4": "What the tab says about the new readouts, and which questions it offers",
    "B1": "The smoker (P1)", "B2": "Other patients, other gaps", "B3": "RDW and albumin: weak readouts of inflammation",
    "C1": "All-cause", "C2": "Two clocks",
    "D1": "Smoking", "D2": "Metabolic and inflammatory levers", "D3": "Scenarios and the absent",
    "D4": "No lever, no cause",
    "E1": "Mixed programs", "E2": "What the shared layers say they cannot do",
    "F1": "No input, no invention", "F2": "Determinism and framing",
}


# ═══════════════════════════ running ═══════════════════════════════════════════

def run_all() -> None:
    """Every entry with a query form goes through POST /query — system prompt, the
    patient block, routing, validation, execution in worker processes, warnings,
    formatting — with ONLY the LLM translator stubbed to return the entry's form.
    So what is checked is everything after translation, exactly as served."""
    import httpx
    import api as api_module
    import core.executor as executor
    from core.llm_translator import TranslationResult
    executor.PLN_WORKER_POOL_SIZE = 2          # one process per query, as served

    payloads = {pid: payload(pid) for pid in PATIENT_TEXT}

    def ask(message: str, form: str, patient: Optional[dict]) -> dict:
        api_module.translate = lambda **kw: TranslationResult(
            metta_query=form, explanation="(translator stubbed by the battery runner)",
            intent="inference", requires_pln_inference=True, confidence_filter=0.0)

        async def go() -> dict:
            transport = httpx.ASGITransport(app=api_module.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://battery",
                                         timeout=600) as c:
                body = {"message": message, "confidence_threshold": 0.0}
                if patient is not None:
                    body["patient"] = patient
                r = await c.post("/query", json=body)
                out = r.json()
                out["_http"] = r.status_code
                return out
        return asyncio.run(go())

    for n, e in enumerate(ENTRIES, 1):
        e.n = n
        if e.tab_check is not None:
            try:
                ok, obs = e.tab_check()
            except Exception as exc:  # noqa: BLE001
                ok, obs = False, f"{type(exc).__name__}: {exc}"
            e.result = {"status": "pass" if ok else "fail", "observed": obs}
        elif e.emits is None:
            e.result = {"status": "live", "observed": "A direct answer with nothing executed — grade live (needs the LLM translator)."}
        else:
            patient = payloads[e.patient] if e.patient else None
            resp = ask(e.query, e.run or e.emits, patient)
            other = ask(e.query, e.run or e.emits, payloads[e.versus]) if e.versus else None
            if e.check is None:                       # the determinism entry
                again = ask(e.query, e.run or e.emits, patient)
                untimed = lambda a: re.sub(r" — \d+ ms", "", a)  # noqa: E731  (the run time)
                same = (resp["_http"] == again["_http"] == 200 and atoms(resp) == atoms(again)
                        and untimed(resp["answer"]) == untimed(again["answer"]))
                ok, obs = same, (f"two runs: {len(atoms(resp))} atom(s) and the rendered answer "
                                 f"identical apart from the run time: {same}")
            elif resp["_http"] != 200:
                ok, obs = False, f"HTTP {resp['_http']}: {json.dumps(resp.get('detail'))[:200]}"
            else:
                try:
                    ok, obs = e.check(resp, other) if e.versus else e.check(resp)
                except Exception as exc:  # noqa: BLE001
                    ok, obs = False, f"{type(exc).__name__}: {exc}"
            e.result = {"status": "pass" if ok else "fail", "observed": obs,
                        "routed": resp.get("routed"), "pln_status": resp.get("pln_status"),
                        "validation_issues": resp.get("validation_issues")}
        print(f"{e.n:3d} {e.result['status']:5s} {e.query[:60]}", flush=True)


# ═══════════════════════════ rendering ═════════════════════════════════════════

CSS = """
@page { size: A4; margin: 22mm 20mm 20mm 20mm; }
:root { --ink:#1d1d1f; --muted:#6e6a66; --rule:#d8d4cf; --accent:#6b2a4a; --gold:#a8742a;
        --panel:#f6f3ef; --ok:#2f6b3a; --bad:#a3262a; --live:#7a6a3a; }
* { box-sizing: border-box; }
body { font-family: "Liberation Serif", "Tinos", "Times New Roman", serif; color: var(--ink);
       font-size: 10.5pt; line-height: 1.45; margin: 0; }
code, .mono { font-family: "DejaVu Sans Mono", "Liberation Mono", monospace; font-size: 8.4pt; }
.eyebrow { font-family: "Liberation Sans", Arial, sans-serif; font-size: 7.5pt; letter-spacing: .18em;
           text-transform: uppercase; color: var(--accent); font-weight: bold; }
.cover { page-break-after: always; padding-top: 34mm; }
.cover h1 { font-size: 40pt; line-height: 1.05; margin: 10mm 0 6mm; letter-spacing: -.01em; }
.cover .rule { width: 26mm; border-top: 1.5px solid var(--accent); margin: 0 0 9mm; }
.lede { font-size: 13.5pt; color: var(--muted); max-width: 150mm; margin-bottom: 14mm; }
.small { font-size: 9.6pt; color: var(--muted); max-width: 150mm; }
.small b { color: var(--ink); }
h2 { font-size: 21pt; margin: 4mm 0 4mm; }
h3 { font-size: 12.5pt; margin: 9mm 0 1mm; padding-bottom: 2mm; border-bottom: 1px solid var(--rule); max-width: 130mm; }
h3 .code { font-family: "Liberation Sans", Arial, sans-serif; font-size: 7.5pt; color: var(--muted);
           letter-spacing: .1em; margin-right: 3mm; font-weight: normal; }
.part { page-break-before: always; border-top: 1.5px solid var(--accent); padding-top: 4mm; }
.intro { color: var(--muted); max-width: 140mm; }
.box { background: var(--panel); border-left: 3px solid var(--accent); padding: 4mm 5mm; margin: 5mm 0; max-width: 140mm; }
.box.gold { border-left-color: var(--gold); }
.box .eyebrow { margin-bottom: 2mm; }
.box.gold .eyebrow { color: var(--gold); }
.box p { margin: 0 0 2.5mm; font-size: 9.8pt; }
.entry { display: grid; grid-template-columns: 10mm 1fr; padding: 3mm 0 2.6mm; border-bottom: 1px solid var(--rule);
         page-break-inside: avoid; }
.num { color: var(--accent); font-weight: bold; font-size: 9.5pt; text-align: right; padding-right: 3mm; }
.q { font-size: 10.6pt; }
.line { font-size: 8.9pt; margin-top: 1mm; color: var(--muted); }
.lab { font-family: "Liberation Sans", Arial, sans-serif; font-size: 6.8pt; letter-spacing: .14em;
       font-weight: bold; color: #9a948e; margin-right: 1.5mm; }
.emits code { color: var(--accent); white-space: pre-wrap; }
.obs code { color: #3a3836; white-space: pre-wrap; }
.pass .tick { color: var(--ok); font-weight: bold; }
.fail .tick { color: var(--bad); font-weight: bold; }
.live .tick { color: var(--live); font-weight: bold; }
table.matrix { border-collapse: collapse; width: 140mm; font-size: 9.4pt; }
table.matrix td { border-bottom: 1px solid var(--rule); padding: 2mm 0; }
table.matrix td.r { text-align: right; color: var(--accent); font-weight: bold; }
table.pt { border-collapse: collapse; font-size: 9pt; margin: 3mm 0; }
table.pt td { padding: 1mm 4mm 1mm 0; vertical-align: top; border-bottom: 1px solid var(--rule); }
.texts { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 4mm; margin-top: 6mm; }
.texts .eyebrow { margin-bottom: 1.5mm; }
pre.pt { background: var(--panel); padding: 3mm; font-size: 7.6pt; white-space: pre-wrap; margin: 0;
         page-break-inside: avoid; break-inside: avoid; }
"""


def esc(s: str) -> str:
    return html.escape(s, quote=False)


def render(date: str) -> str:
    counts = {"pass": 0, "fail": 0, "live": 0}
    for e in ENTRIES:
        counts[e.result.get("status", "live")] += 1
    executed = counts["pass"] + counts["fail"]
    out = [f"<!doctype html><html><head><meta charset='utf-8'><title>LinAge2 Query Battery</title>"
           f"<style>{CSS}</style></head><body>"]
    out.append(f"""
<section class="cover">
  <div class="eyebrow">Evaluation battery · LinAge2 · v1</div>
  <h1>LinAge2<br>Query Battery</h1>
  <div class="rule"></div>
  <p class="lede">{len(ENTRIES)} queries against a patient someone types into the <i>My Patient</i>
  tab — each with the query form it should translate to, the behaviour that counts as a pass,
  and what the system actually returned on {esc(date)}.</p>
  <p class="small"><b>What it is for.</b> A repeatable acceptance pass over the LinAge2 path: plain
  text in, a patient read back and built for one browser session, the clinical clock scored
  in-process, questions about that patient translated, routed to the right space and answered.
  Part A tests the tab; Parts B–D the inference over the clock; Part E questions that cross into
  the rest of the knowledge base; Part F honesty.</p>
  <p class="small"><b>What it is not.</b> Not a benchmark with a score, and not a clinical tool.
  The interesting signal is where years are reported without a cause, where an empty answer is
  correct, and where a refusal protects a number from a wrong unit.</p>
  <p class="small"><b>Verified, not asserted.</b> {executed} of the {len(ENTRIES)} entries were
  executed by <code>scripts/linage2_battery.py</code> — every query form through
  <code>POST /query</code> with only the LLM translator stubbed (system prompt, patient block,
  routing, validation, worker-process execution, warnings all as served), every tab entry
  through the tab's own handlers — and {counts['pass']} passed. The other {counts['live']} have no query form
  (∅): their correct answer is a direct reply, which needs the LLM translator and is graded live.
  Translation itself (question → form) is likewise graded live.</p>
</section>""")
    out.append("""
<section>
  <h2>Reading an entry</h2>
  <p class="intro">Each entry carries the question as a person would type it, the form the
  translator should emit (∅ means a direct answer and nothing executed), the pass criterion, and
  OBSERVED: what the system returned when the form was run against the named patient.</p>
  <div class="box"><div class="eyebrow">The distinction the battery is built around</div>
  <p>Years are not causes. LinAge2 gives every lab a number of years, but its per-lab weight is a
  sex-specific projection whose sign is not the lab's clinical direction (CRP is +4.4 months per SD
  in the female model and −0.2 in the male one). So the knowledge base credits a cause only when the
  person's own value witnesses it — their HbA1c is elevated, they said they smoke. Everything else is
  reported as years and left unexplained.</p>
  <p>Three shapes follow from that and recur below: a lab that adds years with no cause (albumin);
  a lab that is high and still takes years off (glucose in the male model); and a lever that returns
  zero because there is nothing witnessed for it to act on.</p></div>
  <div class="box gold"><div class="eyebrow">Runtime conditions that change how a result reads</div>
  <p><b>The patient lives in one browser session.</b> It is a plain dict in the UI's session state;
  every question rebuilds its atoms into that one query's space. Nothing is written to the
  knowledge base.</p>
  <p><b>LinAge2 runs in its own space.</b> Its atoms never enter the shared space (they crash it); a
  question that needs both is split, and the answers are joined in the order asked.</p>
  <p><b>An empty result is frequently the pass.</b> No absolute risk without a baseline, no lever
  without a route, no LinAge2 for the built-in patients.</p></div>
</section>
<section class="part">
  <div class="eyebrow">Patients</div><h2>Who the questions are about</h2>
  <p class="intro">@@N@@ patients, each typed into the tab as plain text and built by the tab's own
  reader and the in-process LinAge2, always as <code>Caller_Me</code>. P1–P3 are the tab's example
  buttons, shown below exactly as typed; P4, P5 and P7–P11 are one-line variations of P1, and P6 is a patient
  whose labs and diagnoses the knowledge base has no curated edge for.</p>
  <table class="pt">""".replace("@@N@@", str(len(PATIENT_TEXT))))
    for pid in PATIENT_TEXT:
        out.append(f"<tr><td><b>{pid}</b></td><td>{esc(PATIENT_LABEL[pid])}</td></tr>")
    out.append("</table><div class='texts'>")
    for pid in ("P1", "P2", "P3", "P6"):
        out.append(f"<div><div class='eyebrow'>{pid} · as typed</div><pre class='pt'>{esc(PATIENT_TEXT[pid])}</pre></div>")
    out.append("</div></section>")

    current_part = current_sub = None
    for e in ENTRIES:
        part = e.section[0]
        if part != current_part:
            if current_part is not None:
                out.append("</section>")
            eyebrow, title, intro = SECTIONS[part]
            out.append(f"<section class='part'><div class='eyebrow'>{eyebrow}</div><h2>{esc(title)}</h2>"
                       + (f"<p class='intro'>{esc(intro)}</p>" if intro else ""))
            current_part = part
        if e.section != current_sub:
            out.append(f"<h3><span class='code'>{e.section}</span>{esc(SUBSECTIONS[e.section])}</h3>")
            current_sub = e.section
        status = e.result.get("status", "live")
        tick = {"pass": "✓ PASS", "fail": "✗ FAIL", "live": "◌ LIVE"}[status]
        who = (f" · patient {e.patient}" if e.patient else "") + (f" vs {e.versus}" if e.versus else "")
        emits = (f"<div class='line emits'><span class='lab'>EMITS</span><code>{esc(e.emits)}</code></div>"
                 if e.emits else "<div class='line'><span class='lab'>EMITS</span>∅ (direct answer)</div>")
        if e.tab_check is not None:
            emits = f"<div class='line'><span class='lab'>WHERE</span>{esc(e.where)}</div>"
        out.append(
            f"<div class='entry {status}'><div class='num'>{e.n}</div><div>"
            f"<div class='q'>“{esc(e.query)}”<span class='line'>{esc(who)}</span></div>{emits}"
            f"<div class='line'><span class='lab'>PASS</span>{esc(e.passes)}</div>"
            f"<div class='line obs'><span class='lab'>OBSERVED</span><span class='tick'>{tick}</span> "
            f"<code>{esc(e.result.get('observed', ''))}</code></div>"
            f"</div></div>")
    out.append("</section>")

    def nums(pred) -> str:
        return ", ".join(str(e.n) for e in ENTRIES if pred(e))
    matrix = [
        ("Reading plain text: units, plausibility, refusals", nums(lambda e: e.section == "A1")),
        ("Demographics, smoking, questionnaire, BMI", nums(lambda e: e.section == "A2")),
        ("Session-only patient; nothing written to the KB", nums(lambda e: e.section == "A3")),
        ("In-process LinAge2 (exactness, partial panels)", nums(lambda e: e.section in ("B1", "B2"))),
        ("Witness rule: years vs causes", nums(lambda e: e.check in (c_decomp_top, c_hba1c_cause, c_glucose_sign, c_unwitnessed_cotinine, c_younger))),
        ("Imputed inputs totalled apart, never credited", nums(lambda e: e.check in (c_imputed_apart, c_six_labs, c_drivers))),
        ("Hazard, absolute risk, two clocks kept apart; heart risk without GrimAge; first-event note", nums(lambda e: e.section in ("C1", "C2"))),
        ("RDW and albumin as weak inflammation readouts (young reference, gated)",
         nums(lambda e: e.section == "B3" or "c_cf_inflammation_via_marks" in getattr(e.check, "__qualname__", "")
              or e.tab_check in (t_young_reference_note, t_rdw_gate))),
        ("No lever, no cause: a lab or condition the knowledge base has no relation for", nums(lambda e: e.section == "D4")),
        ("The shared layers say 'nothing to work from'; a medication, a heart attack, fasting triglycerides", nums(lambda e: e.section == "E2")),
        ("Suggested questions that depend on the patient", nums(lambda e: e.tab_check in (t_buttons_smoker, t_buttons_healthy, t_buttons_reported_chd))),
        ("Counterfactuals in years; engine-enforced preconditions", nums(lambda e: e.section in ("D1", "D2", "D3"))),
        ("Shared-space questions for a LinAge2 patient (the crash fix)", nums(lambda e: e.check in (c_grim_risk, c_diagnose, c_mixed, c_interleaved, c_grim_decomp))),
        ("Empty is the pass", nums(lambda e: e.check in (c_empty_with_reason, c_omitted, c_builtin_empty))),
        ("Determinism and framing", nums(lambda e: e.section == "F2")),
    ]
    out.append("<section class='part'><div class='eyebrow'>Reference</div><h2>Coverage</h2>"
               "<table class='matrix'>" + "".join(f"<tr><td>{esc(a)}</td><td class='r'>{b}</td></tr>" for a, b in matrix)
               + "</table>")
    out.append(f"""<h3>Recording a run</h3><p class='intro'>Re-run with
    <code>python scripts/linage2_battery.py --date &lt;date&gt;</code>. It rebuilds the patients from
    the tab's example texts, runs every form, and rewrites this document and
    <code>docs/linage2_battery/results.json</code>. A failure is a finding in itself; a pass on an
    entry whose form the translator does not emit is not — grade the question live too.</p>
    <p class='small'>This run: {counts['pass']} passed, {counts['fail']} failed, {counts['live']} to grade live.</p>
    </section></body></html>""")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True, help="the run date printed on the cover")
    ap.add_argument("--no-pdf", action="store_true")
    args = ap.parse_args()
    print("reader: canonical lines, and recorded model readings (the battery never calls the model)")
    run_all()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps({
        "date": args.date,
        "entries": [{"n": e.n, "section": e.section, "query": e.query, "emits": e.emits,
                     "patient": e.patient, "pass_criterion": e.passes, **e.result} for e in ENTRIES],
    }, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    page = OUT / "battery.html"
    page.write_text(render(args.date), encoding="utf-8")
    if not args.no_pdf:
        chrome = (shutil.which("chromium") or "/opt/pw-browsers/chromium")
        mac = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
        if not Path(chrome).exists() and Path(mac).exists():
            chrome = mac
        pdf = OUT / "LinAge2QueryBattery.pdf"
        pdf.unlink(missing_ok=True)
        # Chrome on macOS writes the file and then crashes in teardown (non-zero exit), so the file, not the exit
        # code, is the proof
        done = subprocess.run([chrome, "--headless", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                               f"--print-to-pdf={pdf}", page.as_uri()], capture_output=True, timeout=300)
        if not (pdf.exists() and pdf.stat().st_size > 10_000 and pdf.read_bytes()[:5] == b"%PDF-"):
            raise RuntimeError(f"no PDF was written (exit {done.returncode}): {done.stderr[-400:]!r}")
        print(f"wrote {pdf.relative_to(REPO)}")
    fails = [e for e in ENTRIES if e.result.get("status") == "fail"]
    print(f"{sum(e.result.get('status') == 'pass' for e in ENTRIES)} pass, {len(fails)} fail, "
          f"{sum(e.result.get('status') == 'live' for e in ENTRIES)} live")


if __name__ == "__main__":
    main()

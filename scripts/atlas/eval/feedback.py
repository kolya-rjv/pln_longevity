"""The ALIS clinician feedback tool's input shape, and a mapping of packet ratings onto its reviews.

Read as data from rejuve-bio/chatbot-ALIS @ a8f141d (branch feedback-loop):
- examples/feedback/prediabetes-remission.json: a handoff is
  {"patient_id", "risk_areas": [{"disease_name", "investigational_evidence": [
      {"name", "drugs", "why", "publications": [{"pmid", "title", "url"}]}]}]}
- app/services/feedback_store.py:38-68 (candidates_from_json): patient_id and disease_name must be
  non-empty strings; categories are treatments / investigational_evidence / evidence, each a list;
  every entry needs a non-empty name; identity = digest([patient_id, condition.casefold(), category,
  id or intervention_id or name.casefold()]) must be unique within one handoff.
- feedback_store.py:22, 408-415: a review's decision is support / oppose / uncertain / withdrawn,
  and its rationale must be non-empty.

The tool has no ratings import: clinicians enter reviews in it after importing the handoff. So the
harness emits (1) the handoff, to load the same items into the tool, and (2) a reviews file with
one entry per packet rating, keyed by the tool's own candidate id, ready for a small import script
on the ALIS side. Ids avoid any method name, so the handoff does not hint at either list's origin.
Fields we had to guess are listed in GUESSED_FIELDS and in REPORT.md.
"""
from __future__ import annotations

import hashlib
import json

CATEGORY = "investigational_evidence"
DECISIONS = {"support", "oppose", "uncertain", "withdrawn"}

GUESSED_FIELDS = {
    "patient_id": "one synthetic id per case ('cvd-review-<case_id>'): the tool scopes reviews by patient, and an "
                  "item can appear in many cases; there is no real patient",
    "id": "'cvd-review:<case_id>:<name>' as the upstream id (feedback_store.py:57 reads id or intervention_id); "
          "the format is ours",
    "category": "every item goes under investigational_evidence (ALIS's own atlas puts approved classes under "
                "treatments; the packet lists single compounds, so investigational_evidence fits better)",
    "why": "the packet's plain evidence text; the example's 'why' is a one-sentence research claim",
    "publications.title": "left empty when the KB has only a PMID (no live PubMed lookup)",
    "demo_only": "not set: its meaning beyond the example is not in feedback_store.py",
    "review.rationale": "the clinician's note, or 'Blind packet rating; no note given' when empty, because the tool "
                        "rejects an empty rationale (feedback_store.py:414-415)",
}


def encoded(value) -> str:
    """feedback_store.py:26-27."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(value) -> str:
    """feedback_store.py:30-31."""
    return hashlib.sha256(encoded(value).encode()).hexdigest()


def _review_prefix(case_id: str) -> str:
    """'cvd-review' for a cardiovascular case (ids cvd-...), as always; 'risk-review' for any other risk area."""
    return "cvd-review" if case_id.startswith("cvd-") else "risk-review"


def patient_id(case_id: str) -> str:
    return f"{_review_prefix(case_id)}-{case_id}"


def upstream_id(case_id: str, name: str) -> str:
    return f"{_review_prefix(case_id)}:{case_id}:{name}"


def candidate_id(case_id: str, condition: str, name: str) -> str:
    """The id the tool will give this entry (feedback_store.py:57-60)."""
    return digest([patient_id(case_id), condition.strip().casefold(), CATEGORY, upstream_id(case_id, name)])


def handoff_entry(case_id: str, name: str, why: str, pmids: list[str]) -> dict:
    return {"id": upstream_id(case_id, name), "name": name, "drugs": [name], "why": why,
            "publications": [{"pmid": p, "title": "", "url": f"https://pubmed.ncbi.nlm.nih.gov/{p}/"} for p in pmids]}


def build_handoff(case_id: str, condition: str, entries: list[dict]) -> dict:
    """One handoff per case. Entries are deduplicated and sorted by name, so the file says nothing
    about which list an item came from or where it was ranked."""
    by_name = {e["name"]: e for e in entries}
    return {"patient_id": patient_id(case_id),
            "risk_areas": [{"disease_name": condition, CATEGORY: [by_name[n] for n in sorted(by_name)]}]}


def validate_handoff(data: dict) -> list[dict]:
    """A port of feedback_store.candidates_from_json (lines 38-68); raises ValueError like it does."""
    if not isinstance(data, dict) or not isinstance(data.get("risk_areas"), list):
        raise ValueError("Expected an intervention JSON object with a risk_areas list.")
    patient = data.get("patient_id")
    if not isinstance(patient, str) or not patient.strip():
        raise ValueError("The handoff must include patient_id to scope reviews correctly.")
    result, seen = [], set()
    for area in data["risk_areas"]:
        if not isinstance(area, dict) or not isinstance(area.get("disease_name"), str) or not area["disease_name"].strip():
            raise ValueError("Every risk area needs a disease_name.")
        condition = area["disease_name"].strip()
        for category in ("treatments", "investigational_evidence", "evidence"):
            entries = area.get(category, [])
            if not isinstance(entries, list):
                raise ValueError(category + " must be a list.")
            for item in entries:
                if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"].strip():
                    raise ValueError("Every intervention entry needs a name.")
                name = item["name"].strip()
                upstream = item.get("id") or item.get("intervention_id")
                identity = [patient, condition.casefold(), category, str(upstream) if upstream else name.casefold()]
                key = digest(identity)
                if key in seen:
                    raise ValueError("Duplicate intervention identity in one handoff: " + name)
                seen.add(key)
                result.append({"id": key, "patient_id": patient, "condition": condition,
                               "category": category, "name": name, "data": item})
    if not result:
        raise ValueError("No intervention entries were found in this JSON.")
    return result


def rating_to_review(case_id: str, condition: str, name: str, decision: str, note: str) -> dict:
    d = (decision or "").strip().lower()
    if d not in DECISIONS - {"withdrawn"}:
        raise ValueError(f"decision must be support / oppose / uncertain, got {decision!r}")
    return {"candidate_id": candidate_id(case_id, condition, name), "patient_id": patient_id(case_id),
            "condition": condition, "category": CATEGORY, "name": name, "decision": d,
            "rationale": (note or "").strip() or "Blind packet rating; no note given", "citation": ""}

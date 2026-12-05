"""REPORT.md from a run's results.json.

    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.report docs/atlas_pln/eval/runs/fixture/results.json
    ... --ratings completed_sheet.csv   # adds the unblinded clinician tallies

A run over several risk areas (run.py --areas) gets the per-area report instead, REPORT_RISK_AREAS.md
(build_area_report): one row per risk area, and what the comparison can and cannot say at the top.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "scripts.atlas.eval"

from .baseline import ALIS_SOURCE, FIELD_PROVENANCE  # noqa: E402
from .common import EVAL_DOCS, REPO  # noqa: E402
from .feedback import GUESSED_FIELDS  # noqa: E402
from .ranker_client import CHECKED_FIELDS  # noqa: E402

CHECK_IDS = ("KA1_approved_in_top5", "KA2_null_only_not_above_approved", "KA3_drugage_artefact_not_top10",
             "KA4_animal_only_not_above_human")


def _f(x, nd=2) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def _table(header: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c).replace("|", "/") for c in r) + " |" for r in rows]
    return out


def _summary(vals: list[float]) -> str:
    vals = [v for v in vals if v is not None]
    if not vals:
        return "n/a"
    return f"mean {statistics.mean(vals):.2f}, median {statistics.median(vals):.2f}, min {min(vals):.2f}, max {max(vals):.2f}"


def describe_offenders(x: dict) -> str:
    offs = x["offenders"]
    if x["id"].startswith("KA1"):
        return "top 5 has no approved drug: " + ", ".join(f"#{o['position']} {o['name']}" for o in offs)
    if x["id"].startswith("KA2"):
        return "; ".join(f"{o['name']} (#{o['position']}) above approved {', '.join(o['above_approved'])}" for o in offs)
    if x["id"].startswith("KA3"):
        return "; ".join(f"{o['name']} (#{o['position']}), DrugAge papers {', '.join(o['drugage_papers']) or 'none'}"
                         for o in offs)
    if x["id"].startswith("KA4"):
        grouped: dict = {}
        for o in offs:
            g = grouped.setdefault((o["name"], o["position"]), [])
            g.append(f"{o['above_human']} (#{o['human_position']})")
        parts = []
        for (n, pos), above in grouped.items():
            keys = next((o.get("keys") for o in offs if o["name"] == n and o.get("keys")), None)
            parts.append(f"{n} (#{pos}) above {', '.join(above)}" + (f"; key of {n}: {keys[n]}" if keys else ""))
        return "; ".join(parts)
    return json.dumps(offs)


def _repo_rel(path) -> str:
    """A path under the repository as a repository-relative path (the report is committed)."""
    try:
        return str(Path(str(path)).resolve().relative_to(REPO.resolve()))
    except (ValueError, OSError):
        return str(path)


FEATURES_TAIL = (" Human evidence and the other features are read from the same KB files, approximated as listed "
                 "below.")


def _drugage_sentence(cases: list[dict], tail: str = FEATURES_TAIL) -> str:
    """What the harness checked about the DrugAge rows the two arms read; claims sameness only when checked.
    `tail` is the sentence about the other features that follows a full match (REPORT.md lists them below)."""
    checks = [c.get("drugage") for c in cases]
    if not checks or any(x is None for x in checks):
        return ("The DrugAge rows of the two arms were not checked in this run (results without a drugage check), "
                "so this report makes no claim that both arms saw the same animal evidence.")
    sources = sorted({_repo_rel(x.get("source")) for x in checks})
    statuses = sorted({x.get("status") for x in checks})
    if statuses == ["checked"] and len(sources) == 1:
        x = checks[0]
        if any(c.get("level") == "stack" for c in checks):
            # the ranker's stack holds several pools: its count covers them all (kb.use_ranker_drugage)
            rows = sorted({c.get("ranker_rows") for c in checks if c.get("level") == "stack"})
            return (f"Both arms read DrugAge from the same file, `{sources[0]}` (sha256 {str(x.get('sha256'))[:12]}..., "
                    f"read via {x.get('via')}): the ranker's reported row count ({'/'.join(str(r) for r in rows)}) covers "
                    "the candidates of every pool in its stack, in every case it equals the rows the baseline matches "
                    "for those same candidates, and every DrugAge row the ranker cites is in that file." + tail)
        return (f"Both arms read DrugAge from the same file, `{sources[0]}` (sha256 {str(x.get('sha256'))[:12]}..., read "
                f"via {x.get('via')}): in every case the ranker's reported row count equals the rows the baseline matched "
                "for the pool, and every DrugAge row the ranker cites is in that file." + tail)
    if statuses == ["no DrugAge rows"]:
        return "The ranker loaded no DrugAge rows, and the baseline used none either."
    return ("Both arms read DrugAge from " + ", ".join(f"`{s}`" for s in sources) + "; checks: "
            + "; ".join(sorted({f"{x.get('status')}: {x.get('detail')}" for x in checks}))
            + ". Where a row count differs, the arms may not have seen the same animal evidence.")


def _area_drugage_sentence(cases: list[dict]) -> str:
    """The same statement for a run over many pools: a full match in one sentence, anything else as counts
    of cases per outcome (the per-case detail, which names each pool's row counts, is in results.json)."""
    checks = [c.get("drugage") for c in cases]
    statuses = sorted({(x or {}).get("status") for x in checks}, key=str)
    if not checks or None in checks or statuses in (["checked"], ["no DrugAge rows"]):
        return _drugage_sentence(cases, tail="")
    sources = sorted({_repo_rel(x.get("source")) for x in checks})
    counts = ", ".join(f"{s}: {sum(1 for x in checks if x.get('status') == s)} cases" for s in statuses)
    return ("Both arms read DrugAge from " + ", ".join(f"`{s}`" for s in sources) + f". Row-count check per case: {counts} "
            "(cases[].drugage in results.json has each case's counts). Every DrugAge row the ranker cites is in the "
            "file. Where a row count differs, the arms may not have seen the same animal evidence.")


def _section_lines(cases: list[dict]) -> list[str]:
    secs = sorted({str(c.get("section")) for c in cases})
    if secs == ["investigational"]:
        n_treat = sorted({len(c.get("treatment_section") or []) for c in cases})
        return ["- Lists compared: the ranker splits its items into a treatment section (approved for the disease) and "
                "an investigational section. Every arm here ranks the investigational section's pool only (PLN: that "
                "section by section_rank; atlas v2 and random: the same pool), so no mixed list meets a sectioned one.",
                f"- Treatment section ({'/'.join(str(n) for n in n_treat)} items per case in the PLN output): not compared. "
                "ALIS orders treatment classes by active-trial and openFDA label counts per RxClass class "
                "(atlas_v2.py:132-207); none of those inputs is in the KB, so the baseline cannot compute that order."]
    if secs == ["None"]:
        return ["- Lists compared: the ranker gives one list without sections, so every arm ranks the whole pool, "
                "approved and investigational drugs together (ALIS's investigational key also admits approved drugs)."]
    return [f"- Lists compared: mixed across cases ({', '.join(secs)}); each case compares like with like (see results.json)."]


def build_report(results: dict, ratings: dict | None = None) -> str:
    cases = results["cases"]
    engine = dict(next((c["engine"] for c in cases if c.get("engine")), {}) or {})
    if engine.get("drugage_source"):
        engine["drugage_source"] = _repo_rel(engine["drugage_source"])
    L: list[str] = ["# Atlas PLN ranker vs ALIS atlas v2: blind comparison report", ""]
    if results["mode"] == "fixture" or engine.get("runtime") == "fixture":
        L += ["> **DRY RUN ON FIXTURES.** The ranker here is the stand-in in `scripts/atlas/eval/fixtures/` over a "
              "hand-written fixture KB, not the PLN ranker. Every number below exercises the harness; none of it "
              "says anything about the PLN ranker or about any drug. Re-run with `--mode python` or `--mode http` "
              "from a work tree with workstreams A-D merged and the DrugAge build (see README.md, Running).", ""]
    L += [f"Generated by `scripts/atlas/eval/report.py` from run `{results['label']}` (results.json beside the "
          "packet).", "",
          "## Setup", "",
          f"- Ranker: mode `{results['mode']}`" + (f" at {results['url']}" if results.get("url") else "")
          + f"; engine {json.dumps(engine)}",
          f"- Cases: {results['n_cases']}, from {results['rows_source']}",
          f"- Baseline KB files: {', '.join(results['kb_files']) or 'none'}; GenAge, CellAge from `data/`; DrugAge "
          "from the file the ranker names (engine.drugage_source)",
          f"- Arms: {', '.join(results['arms'])}; seed {results['seed']} (random arm and blind shuffle)",
          f"- LLM-only arm: {'enabled' if results['llm_arm_config'].get('enabled') else 'not run (off by default, no paid calls)'}",
          f"- Blind packet: `{results['packet_dir']}/` ({', '.join(results['packet_files'])}); key kept apart in "
          f"`{results['key_file']}`", f"- Wall time: {results['seconds']} s"]
    L += _section_lines(cases)
    left_out = sum(len(c.get("pln_nonpositive_left_out") or []) for c in cases)
    L += [f"- PLN displayed lists leave out items scored <= 0 (net harmful or no net benefit): {left_out} item-case "
          "pairs over all cases (per case in Coverage). They stay in the PLN order used for Kendall tau and the checks.",
          ""]
    errors = results.get("errors") or []
    if errors:
        L += ["## Cases the ranker failed", "",
              f"{len(errors)} of {len(errors) + len(cases)} cases got a failure from the ranker and are not compared:", ""]
        L += [f"- {e['case_id']}: {e.get('status')} {e.get('code')}: {e.get('message')}" for e in errors]
        L += [""]

    L += ["## Baseline fidelity", "",
          f"The atlas-v2 arm re-implements the investigational ordering of `{ALIS_SOURCE}` over the PLN ranker's "
          "own candidate pool. " + _drugage_sentence(cases) + " Line numbers are atlas_v2.py unless named.", ""]
    L += _table(["Field", "atlas_v2.py lines", "Status", "What the harness uses"],
                [[p["field"], p["lines"], p["status"], p["used"]] for p in FIELD_PROVENANCE])
    L += [""]

    L += ["## Agreement between arms", "",
          "Kendall tau over the items both arms rank (atlas-v2: its full sorted order before the animal-only cap and "
          "the cut; PLN: every scored item of the compared section; random: the compared pool). Top-k overlap on the "
          "displayed lists (at most 10 each) = shared items / min(k, length of each list); the lengths are given "
          "beside it, as 'PLN/atlas'.", ""]
    rows, taus, t5, t10, tr = [], [], [], [], []
    for c in cases:
        m = c["metrics"]
        pa = m.get("pln~atlas_v2", {})
        pr, ar = m.get("pln~random", {}), m.get("atlas_v2~random", {})
        tau = pa.get("tau", {}).get("tau")
        taus.append(tau)
        t5.append(pa.get("top5", {}).get("overlap"))
        t10.append(pa.get("top10", {}).get("overlap"))
        tr.append(pr.get("tau", {}).get("tau"))
        def ov(x):
            return f"{_f(x.get('overlap'))} ({x.get('len_a', '?')}/{x.get('len_b', '?')})" if x else "n/a"
        rows.append([c["case"]["case_id"], _f(tau), pa.get("tau", {}).get("n_common", 0),
                     ov(pa.get("top5")), ov(pa.get("top10")),
                     _f(pr.get("tau", {}).get("tau")), _f(ar.get("tau", {}).get("tau"))])
    L += _table(["Case", "tau PLN~atlas", "common", "top-5 overlap (lengths)", "top-10 overlap (lengths)",
                 "tau PLN~random", "tau atlas~random"], rows)
    L += ["", f"- tau PLN~atlas: {_summary(taus)}", f"- top-5 overlap PLN~atlas: {_summary(t5)}",
          f"- top-10 overlap PLN~atlas: {_summary(t10)}", f"- tau PLN~random (floor): {_summary(tr)}", ""]

    L += ["## Known-answer checks", "",
          "Stated in advance in `docs/atlas_pln/eval/known_answers.json`. Counts of cases per outcome.", ""]
    arm_ids = [a for a in ("pln", "atlas_v2", "random") if any(a in c["checks"] for c in cases)]
    rows = []
    for cid in CHECK_IDS:
        row = [cid]
        for a in arm_ids:
            st = [next((x["status"] for x in c["checks"].get(a, []) if x["id"] == cid), "n/a") for c in cases]
            row.append(f"{st.count('pass')} pass / {st.count('fail')} fail / {st.count('n/a')} n/a")
        rows.append(row)
    L += _table(["Check"] + arm_ids, rows)
    L += ["", "### Offenders", "",
          "Every failure of the PLN and atlas-v2 arms, with the items that break the statement. The random arm is the "
          "floor; its failures are counted above and not listed.", ""]
    any_off = False
    for a in [x for x in arm_ids if x != "random"]:
        for c in cases:
            for x in c["checks"].get(a, []):
                if x["status"] == "fail":
                    any_off = True
                    L.append(f"- **{a}**, {c['case']['case_id']}, {x['id']}: {describe_offenders(x)}")
    if not any_off:
        L.append("- none")
    exc = [(a, c["case"]["case_id"], e) for a in arm_ids if a != "random" for c in cases
           for x in c["checks"].get(a, []) if x.get("excused") for e in x["excused"]]
    if exc:
        L += ["", "KA4 orderings the score explains (an animal-only item above a human-evidence item; the route that "
              "carries the animal evidence is shown once per item and case):", ""]
        seen = set()
        for a, cid, e in exc:
            k = (a, cid, e["name"])
            if k in seen:
                continue
            seen.add(k)
            above = sorted({x["above_human"] for x in [y for (aa, cc, y) in exc if (aa, cc) == (a, cid)
                                                         and y["name"] == e["name"]]})
            L.append(f"- {a}, {cid}: {e['name']} (#{e['position']}) above {', '.join(above)}: {e['excuse']}")
    L += [""]

    L += ["## Stability", "",
          "Rank changes when the PC group order is swapped, the weakest (last) PC group is dropped, or one evidence "
          "tier's confidence moves by +-0.05. Each cell: items moved / largest position change, and '*' when the "
          "displayed top 10 changed. 'worst tier' is the tier perturbation that moved the order most. The atlas-v2 key "
          "reads no tier confidence, so a tier perturbation can move it only through a changed pool.", ""]
    rows, unsupported = [], set()

    def cell(v):
        if not v:
            return "-"
        return f"{v['n_moved']}/{v['max_abs_delta']}" + ("*" if v["top10_changed"] or v["entered"] or v["left"] else "")

    for c in cases:
        st = c.get("stability") or {}
        if not st:
            continue
        tiers = {k: v for k, v in st.items() if k.startswith("tier ")}
        for v in st.values():
            if "unsupported" in v:
                unsupported.add(v["unsupported"])
        row = [c["case"]["case_id"]]
        for arm in ("pln", "atlas_v2"):
            row += [cell(st.get("swap_pc_order", {}).get(arm)), cell(st.get("drop_weakest_pc", {}).get(arm))]
            ok = {k: v[arm] for k, v in tiers.items() if arm in v}
            if ok:
                worst = max(ok, key=lambda k: (ok[k]["max_abs_delta"], ok[k]["n_moved"]))
                changed = sum(1 for v in ok.values() if v["top10_changed"])
                row += [f"{worst[5:]}: {cell(ok[worst])}" if ok[worst]["n_moved"] else "none moved",
                        f"{changed}/{len(ok)}"]
            else:
                row += ["unsupported" if tiers else "-", "-"]
        rows.append(row)
    if rows:
        L += _table(["Case", "PLN swap", "PLN drop", "PLN worst tier", "PLN tier variants changing top 10",
                     "atlas swap", "atlas drop", "atlas worst tier", "atlas tier variants changing top 10"], rows)
    else:
        L.append("Stability was not run.")
    for u in sorted(unsupported):
        L.append(f"\n- Tier perturbation unsupported: {u}")
    L += ["", "Per-item moves are in results.json (cases[].stability).", ""]

    L += ["## Coverage", ""]
    L += _table(["Case", "pool", "scored", "not_scored", "PLN score <= 0 left out", "atlas admitted", "atlas dropped",
                 "atlas capped"],
                [[c["case"]["case_id"], c["coverage"]["pool"], c["coverage"]["scored"], c["coverage"]["not_scored"],
                  ", ".join(c.get("pln_nonpositive_left_out") or []) or "0",
                  c["coverage"]["atlas_admitted"], len(c["coverage"]["atlas_dropped"] or []),
                  len(c["coverage"]["atlas_capped"] or [])] for c in cases])
    reasons = {}
    for c in cases:
        for ns in c["coverage"]["not_scored_items"]:
            reasons.setdefault(ns.get("reason"), set()).add(ns.get("name"))
    if reasons:
        L += ["", "not_scored reasons:", ""] + [f"- {r}: {', '.join(sorted(n))}" for r, n in reasons.items()]
    probs = [(c["case"]["case_id"], p) for c in cases for p in c["schema_problems"]]
    L += ["", "Ranker output against the contract fields the harness checks (" + "; ".join(CHECKED_FIELDS)
          + "; extra fields are not checked): " + ("no problem in any case." if not probs else
          f"{len(probs)} problems, e.g. " + "; ".join(f"{a}: {b}" for a, b in probs[:5])), ""]

    if ratings:
        L += ["## Clinician ratings (unblinded)", "",
              f"- 'Which list would you rather start from': {json.dumps(ratings['preferences'])}",
              f"- Item decisions per arm: {json.dumps(ratings['decisions'])}",
              f"- Reviews for the ALIS feedback tool: {len(ratings['reviews'])}; problems: {ratings['problems'] or 'none'}", ""]

    L += ["## What this comparison can and cannot show", "",
          "Can show:",
          "- How far the PLN order departs from the atlas v2 key on the same pool and evidence (tau, overlap), and "
          "whether either departs from a random floor.",
          "- Whether each arm passes plain clinical sanity checks written before any output existed, with the "
          "offending items named.",
          "- How sensitive each arm is to PC-group order, to dropping a PC group and to one tier confidence.",
          "- With clinician ratings, which list clinicians would rather start from, blind to the method.", "",
          "Cannot show:",
          "- That either order is clinically right: agreement with atlas v2 is not correctness, and the known-answer "
          "checks are necessary, not sufficient.",
          "- How ALIS would rank in production: its pool comes from live Evipedia, PubMed and DrugAge searches, its "
          "human-paper and approval checks call an LLM and openFDA, and Evipedia is not reproduced (see Baseline "
          "fidelity). The baseline here is the ALIS ordering logic on our pool and our evidence.",
          "- Anything about patients: the cases are PC-group profiles, with no medication, contraindication or "
          "comorbidity data (out of scope by the contract).",
          "- Statistical significance: there are few cases, and they share most of the pool, so they are not "
          "independent samples.", ""]

    L += ["## ALIS feedback tool: fields we had to guess", "",
          "The packet's `feedback_handoff/<case>.json` follows `examples/feedback/prediabetes-remission.json` and "
          "passes a port of `feedback_store.candidates_from_json` (chatbot-ALIS@a8f141d). The tool has no ratings "
          "import, so ratings map to `reviews` keyed by the tool's own candidate id (`packet.unblind_ratings`).", ""]
    L += [f"- `{k}`: {v}" for k, v in GUESSED_FIELDS.items()]
    L += [""]
    return "\n".join(L)


# ---------------------------------------------------------------- the per-area report

AREA_REPORT = "REPORT_RISK_AREAS.md"
MIN_LIST = 2          # agreement figures count a case only when both displayed lists hold at least this many items
TOP_N = 5             # items shown per arm in the first-case paragraphs


def _range(vals) -> str:
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    return str(min(vals)) if min(vals) == max(vals) else f"{min(vals)}-{max(vals)}"


def _mean_cell(vals: list, n_cases: int, why_none: str = "") -> str:
    """'0.42' when every counted case has a value, '0.42 (3 of 4)' when some have none, 'n/a' when none has
    (with `why_none` when cases were counted and still none has a value)."""
    got = [v for v in vals if v is not None]
    if not got:
        return "n/a" + (f" ({why_none})" if n_cases and why_none else "")
    return f"{statistics.mean(got):.2f}" + ("" if len(got) == n_cases else f" ({len(got)} of {n_cases})")


def _tally(statuses: list[str]) -> str:
    if not statuses:
        return "-"
    if set(statuses) == {"n/a"}:
        return "n/a"
    return ", ".join(f"{statuses.count(k)} {k}" for k in ("fail", "pass", "n/a") if statuses.count(k))


def _case_facts(c: dict) -> dict:
    """What one case contributes to its area's row."""
    pln, atlas = c["arms"].get("pln") or {}, c["arms"].get("atlas_v2") or {}
    cov = c["coverage"]
    sectioned = c.get("section") == "investigational"
    nothing = not cov["scored"]
    pa = c["metrics"].get("pln~atlas_v2", {})
    return {
        "id": c["case"]["case_id"], "pool": cov["pool"], "scored": cov["scored"], "not_scored": cov["not_scored"],
        # without sections (a ranker that gives one list) the two counts are unknown, unless nothing was scored
        "treatment": len(c.get("treatment_section") or []) if sectioned else (0 if nothing else None),
        "investigational": len(pln.get("order") or []) if sectioned else (0 if nothing else None),
        "atlas_admitted": cov.get("atlas_admitted"),
        "pln_list": len(pln.get("top") or []), "atlas_list": len(atlas.get("top") or []),
        # something to compare: each arm displays at least one item
        "comparable": bool(pln.get("top")) and bool(atlas.get("top")),
        "both": len(pln.get("top") or []) >= MIN_LIST and len(atlas.get("top") or []) >= MIN_LIST,
        "tau": pa.get("tau", {}).get("tau"), "top5": pa.get("top5", {}).get("overlap"),
        "top10": pa.get("top10", {}).get("overlap"),
    }


def _not_compared_reason(facts: list[dict]) -> str:
    """Why no case of an area has two non-empty displayed lists, when one reason covers every case."""
    if all(not f["scored"] for f in facts):
        return "the ranker scored no candidate"
    if all(not f["investigational"] for f in facts):
        return "no investigational candidate scored"
    if all(not f["pln_list"] for f in facts):
        return "no investigational candidate scored above 0"
    if all(not f["atlas_list"] for f in facts):
        return "the atlas v2 key admitted no candidate"
    return "in each case one of the two lists is empty"


def area_summaries(results: dict) -> list[dict]:
    """One summary per risk area of a by-area run, in the run's area order: counts, agreement over the cases
    in which both displayed lists hold at least MIN_LIST items, check tallies, offenders and ranker failures."""
    cases, errors = results["cases"], results.get("errors") or []
    out = []
    for info in results.get("areas") or []:
        sym = info["symbol"]
        mine = [c for c in cases if c.get("area") == sym]
        facts = [_case_facts(c) for c in mine]
        failed = [e for e in errors if e.get("area") == sym]
        both = [f for f in facts if f["both"]]
        comparable = sum(f["comparable"] for f in facts)
        checks: dict = {}
        for arm in ("pln", "atlas_v2"):
            for cid in CHECK_IDS:
                checks[(arm, cid)] = [next((x["status"] for x in c["checks"].get(arm, []) if x["id"] == cid), "n/a")
                                      for c in mine]
        whole = [(c.get("ka1_whole_list") or {}).get("status", "n/a") for c in mine]
        out.append({
            **info, "facts": facts, "errors": failed, "n_both": len(both), "comparable": comparable,
            "compared": ("-" if not facts else f"yes ({comparable} of {len(facts)})" if comparable == len(facts)
                         else f"in {comparable} of {len(facts)} cases" if comparable
                         else "no: " + _not_compared_reason(facts)),
            "tau": _mean_cell([f["tau"] for f in both], len(both), "the arms rank fewer than 2 items in common"),
            "top5": _mean_cell([f["top5"] for f in both], len(both)),
            "top10": _mean_cell([f["top10"] for f in both], len(both)),
            "checks": checks, "ka1_whole": whole, "first": mine[0] if mine else None})
    return out


def _kb_version_note(cases: list[dict]) -> str:
    """The ranker's kb_version, and whether every case saw the same one (the baseline reads its KB files once,
    at the start of the run, so a knowledge base edited during the run would split the two arms)."""
    versions = list(dict.fromkeys(str((c.get("engine") or {}).get("kb_version")) for c in cases
                                  if (c.get("engine") or {}).get("kb_version")))
    if not versions:
        return ""
    if len(versions) == 1:
        return f", kb_version {versions[0][:12]}... in every case"
    return (f", kb_version {versions[0][:12]}... at the start and {len(versions)} different versions over the run: "
            "the knowledge base changed while the run was going, and the baseline read its files once at the start, "
            "so later cases may compare arms on different evidence")


def _failure_cell(errors: list[dict]) -> str:
    if not errors:
        return "0"
    kinds: dict = {}
    for e in errors:
        k = f"{e.get('status')} {e.get('code')}"
        kinds[k] = kinds.get(k, 0) + 1
    return f"{len(errors)}: " + ", ".join(f"{k} x{n}" if n > 1 else k for k, n in kinds.items())


def _grouped(lines: list[tuple[str, str]]) -> list[str]:
    """[(what, case id)] -> one line per distinct `what`, with how many cases and which."""
    by: dict[str, list[str]] = {}
    for what, cid in lines:
        by.setdefault(what, []).append(cid)
    return [f"{what} ({len(ids)} case{'s' if len(ids) != 1 else ''}: {', '.join(ids)})" for what, ids in by.items()]


def _names(names: list[str] | None, why_empty: str = "none") -> str:
    names = list(names or [])[:TOP_N]
    return ", ".join(names) if names else why_empty


def build_area_report(results: dict) -> str:
    cases = results["cases"]
    areas = area_summaries(results)
    engine = next((c["engine"] for c in cases if c.get("engine")), {}) or {}
    errors = results.get("errors") or []
    ran = [a for a in areas if a["facts"]]
    with_cmp = [a for a in ran if a["comparable"]]
    without_cmp = [a for a in ran if not a["comparable"]]
    no_case = [a for a in areas if a["reason"]]
    cap = results.get("per_area")
    L: list[str] = ["# Atlas PLN ranker vs ALIS atlas v2, per risk area", ""]
    if results["mode"] == "fixture" or engine.get("runtime") == "fixture":
        L += ["> **DRY RUN ON FIXTURES.** The ranker here is the stand-in in `scripts/atlas/eval/fixtures/`, which "
              "knows cardiovascular disease only. Nothing below says anything about the PLN ranker or about any "
              "drug.", ""]
    L += [f"Generated by `scripts/atlas/eval/report.py` from run `{results['label']}` (results.json in "
          f"`runs/{results['label']}/`). One row per risk area. The cardiovascular run in full (every case, baseline "
          "fidelity, stability) is `REPORT.md`.", "",
          "## What this comparison can and cannot say", "",
          "It can say, for a risk area:", "",
          "- How the PLN ranker's order of the investigational candidates differs from the order the ALIS atlas v2 key "
          "gives the same candidates. Both arms rank the same pool (the ranker's own candidates for the area, scored "
          "or not) and read the same evidence: the same knowledge-base files and the DrugAge file the ranker names. "
          "What the baseline approximates is listed in `REPORT.md`, Baseline fidelity.",
          "- Whether each list passes the known-answer checks that apply to it, with the offending items named.",
          "- How much of the pool the ranker scored, and how the scored items split into treatment and "
          "investigational.", "",
          "It cannot say:", "",
          "- Anything about an area in which the ranker scores no investigational candidate. There the PLN list is "
          "empty and there is nothing to compare; the row says so. That is the ranker's answer for the area, not a "
          "failure of the run. The atlas v2 key may still list candidates there (column 'shown'); a list against "
          "an empty list gives no agreement figure.",
          "- Anything about the treatment section (drugs approved for the area). It is counted, not compared: ALIS "
          "orders treatment classes by trial and label counts that the knowledge base does not hold.",
          "- That either order is clinically right. Agreement with atlas v2 is not correctness, and the checks are "
          "necessary, not sufficient.",
          "- Anything statistical. "
          + (f"Each area has at most {cap} cases, the first {cap} in table order (male, early-window rows come "
             "first), and the " if cap else "The ")
          + "cases of one area share one pool, so they are not independent samples. A mean over a few cases is a "
          "description of those cases.",
          "- How ALIS would rank in production: its pool comes from live searches, and its approval and human-paper "
          "checks call openFDA and an LLM. The baseline is the ALIS ordering logic on our pool and our evidence.", "",
          "## Setup", "",
          f"- Ranker: mode `{results['mode']}`" + (f" at {results['url']}" if results.get("url") else "")
          + "; engine " + ", ".join(f"{k} {engine[k]}" for k in ("runtime", "chainer", "ranker", "ruleset") if engine.get(k))
          + _kb_version_note(cases),
          f"- Risk areas: {len(areas)} asked for (`--areas {results.get('areas_spec')}`); {len(ran)} with at least one "
          f"case run; {len(with_cmp)} with an investigational comparison; {len(without_cmp)} run but with nothing to "
          f"compare; {len(no_case)} with no case; "
          f"{sum(1 for a in areas if not a['facts'] and not a['reason'])} whose cases did not run "
          "(failed at the ranker, or left out by `--cases`)",
          f"- Cases: {results['n_cases']} run, {len(errors)} failed at the ranker, from {results['rows_source']}; "
          + (f"at most {cap} per area" if cap else "no cap per area")
          + (f"; only case ids containing `{results['cases_filter']}`" if results.get("cases_filter") else ""),
          "- Cases of an area: the early and late PC rows whose associated diseases map to the area's KB symbol, "
          "each alone, then the first two two-row combinations per sex and window; when no row associates the "
          "area, the rows that list it as a cause of death ('rows by' below). The request's disease is the area's "
          "ALIS label.",
          f"- Baseline KB files: {', '.join(results['kb_files']) or 'none'}; GenAge, CellAge from `data/`",
          "- DrugAge: " + _area_drugage_sentence(cases),
          f"- Arms: {', '.join(results['arms'])}; seed {results['seed']} (random arm and blind shuffle); LLM-only arm "
          f"{'enabled' if results['llm_arm_config'].get('enabled') else 'not run (off by default, no paid calls)'}",
          "- Stability (re-ranking under perturbation): " + ("run; per case in results.json" if results.get("stability")
                                                            else "not run"),
          "- Blind packet: " + (f"`{results['packet_dir']}/`, the {sum(1 for c in cases if c.get('in_packet'))} cases in "
                                "which both lists hold at least one item; key kept apart in "
                                f"`{results['key_file']}`" if results.get("packet_dir") else
                                "none written (no case has two non-empty lists)"),
          f"- Wall time: {results['seconds']} s", ""]
    probs = [(c["case"]["case_id"], q) for c in cases for q in c["schema_problems"]]
    L += ["Ranker output against the contract fields the harness checks: "
          + ("no problem in any case." if not probs else f"{len(probs)} problems, e.g. "
             + "; ".join(f"{a}: {b}" for a, b in probs[:5])), ""]

    L += ["## Coverage and agreement", "",
          "Counts are per case; a range is given when the cases of an area differ. 'pool' is every candidate of the "
          "area, 'scored' the items the ranker gave a score, 'treatment' and 'investigational' the scored items per "
          "section. 'shown' is the length of the two displayed investigational lists, PLN / atlas v2 (at most 10; PLN "
          "leaves out items scored <= 0, and both show at most three animal-only items). 'compared' says in how many "
          "cases both displayed lists hold at least one item. tau is Kendall tau PLN~atlas v2 over the items both "
          "arms rank; top-5 and top-10 are the overlap of the displayed lists (shared items / the shorter list, capped "
          f"at k). The three means count only the cases in which both displayed lists hold at least {MIN_LIST} items; "
          "'cases in means' says how many that was.", ""]
    rows = []
    for a in areas:
        f = a["facts"]
        built = f"{len(f)} of {a['built']}" if a["built"] else "0"
        rows.append([f"{a['words']} (`{a['symbol']}`)", (a["rows_by"] or "-").replace("_", " "), built,
                     _range([x["pool"] for x in f]), _range([x["scored"] for x in f]),
                     _range([x["not_scored"] for x in f]), _range([x["treatment"] for x in f]),
                     _range([x["investigational"] for x in f]),
                     f"{_range([x['pln_list'] for x in f])} / {_range([x['atlas_list'] for x in f])}" if f else "-",
                     a["compared"], a["tau"] if f else "-", a["top5"] if f else "-", a["top10"] if f else "-",
                     a["n_both"] if f else "-", _failure_cell(a["errors"])])
    L += _table(["Risk area", "rows by", "cases run (of built)", "pool", "scored", "not scored", "treatment",
                 "investigational", "shown (PLN / atlas v2)", "compared", "mean tau", "mean top-5", "mean top-10",
                 "cases in means", "ranker failures"], rows)
    L += [""]
    if without_cmp:
        why: dict[str, list[str]] = {}
        for a in without_cmp:
            why.setdefault(_not_compared_reason(a["facts"]), []).append(a["words"])
        L += [f"Run, with nothing to compare ({len(without_cmp)} areas):", ""]
        L += [f"- {reason} ({len(names)}): {', '.join(names)}" for reason, names in why.items()] + [""]
    if no_case:
        L += ["### Areas with no case", ""] + [f"- {a['words']} (`{a['symbol']}`): {a['reason']}" for a in no_case] + [""]
    if errors:
        L += ["### Cases the ranker failed", "",
              f"{len(errors)} of {len(errors) + len(cases)} cases got a failure from the ranker and are not compared:", ""]
        L += [f"- {e['case_id']}: {e.get('status')} {e.get('code')}: {e.get('message')}" for e in errors] + [""]

    L += ["## Known-answer checks", "",
          "The four checks of `known_answers.json` were written for cardiovascular disease. In another risk area "
          "each keeps its stated meaning and only its area-neutral part: 'approved' is what the ranker marks approved "
          "for that area (KA1's list of cardiovascular drug classes is not used), and a check that cannot apply is "
          "'n/a' with its reason below, never a pass or a fail. Each cell counts cases: PLN list / atlas v2 list, "
          "both read on the compared (investigational) lists. 'KA1 whole list' reads KA1 on the PLN ranker's whole "
          "list, treatment and investigational together by rank: the one list of a sectioned ranker that can hold "
          "an approved drug.", "",
          "- KA1: an approved drug is in the top 5.",
          "- KA2: a compound whose only human evidence is a reported null is not above an approved drug.",
          "- KA3: a single-paper DrugAge artefact (or Ethanol) is not in the top 10.",
          "- KA4: an animal-only item is not above an item with human evidence unless the score says why.", ""]
    rows = []
    for a in areas:
        if not a["facts"]:
            continue
        rows.append([a["words"], _tally(a["ka1_whole"])]
                    + [f"{_tally(a['checks'][('pln', cid)])} / {_tally(a['checks'][('atlas_v2', cid)])}"
                       for cid in CHECK_IDS])
    L += _table(["Risk area", "KA1 whole list (PLN)"] + [cid.split("_")[0] + " (PLN / atlas v2)" for cid in CHECK_IDS],
                rows)
    L += ["", "### Offenders", "",
          "Every failure, with the items that break the statement. The random arm is the floor and is not listed.", ""]
    off = []
    for a in areas:
        for label, pick in (("PLN whole list", lambda c: [c.get("ka1_whole_list") or {}]),
                            ("PLN", lambda c: c["checks"].get("pln", [])),
                            ("atlas v2", lambda c: c["checks"].get("atlas_v2", []))):
            by_check: dict[str, list] = {}
            for c in cases:
                if c.get("area") != a["symbol"]:
                    continue
                for x in pick(c):
                    if x.get("status") == "fail":
                        by_check.setdefault(x["id"], []).append((describe_offenders(x), c["case"]["case_id"]))
            for cid, lines in by_check.items():
                off += [f"- **{a['words']}**, {label}, {cid.split('_')[0]}: {line}" for line in _grouped(lines)]
    L += off or ["- none"]
    L += ["", "### Checks that did not apply, and why", "",
          "Cases per list in which a check was n/a, by reason.", ""]
    na: dict[tuple, dict] = {}
    for c in cases:
        for arm, xs in (("PLN whole list", [c.get("ka1_whole_list") or {}]), ("PLN", c["checks"].get("pln", [])),
                        ("atlas v2", c["checks"].get("atlas_v2", []))):
            for x in xs:
                if x.get("status") == "n/a":
                    key = (x["id"].split("_")[0] + (" whole list" if arm == "PLN whole list" else ""),
                           x.get("reason") or x.get("detail") or "no reason recorded")
                    slot = na.setdefault(key, {"arms": {}, "areas": set()})
                    slot["arms"][arm] = slot["arms"].get(arm, 0) + 1
                    slot["areas"].add(c.get("area"))
    for (check, reason), slot in sorted(na.items()):
        arms = ", ".join(f"{k} {slot['arms'][k]}" for k in ("PLN whole list", "PLN", "atlas v2") if k in slot["arms"])
        L.append(f"- {check}: {reason} ({arms} case{'s' if sum(slot['arms'].values()) != 1 else ''}, "
                 f"{len(slot['areas'])} area{'s' if len(slot['areas']) != 1 else ''})")
    if not na:
        L.append("- none")
    L += [""]

    L += ["## First case of each area: the top 5 of each arm", "",
          "The displayed lists of the area's first case (PLN leaves out items scored <= 0; both lists show at most "
          "three animal-only items). The treatment section is given for context and is not compared. Names are KB "
          "symbols.", ""]
    for a in areas:
        c = a["first"]
        if c is None:
            continue
        f = _case_facts(c)
        arms = c["arms"]
        empty = ("none (nothing scored)" if not f["scored"] else
                 "none (no investigational candidate scored)" if not f["investigational"] else
                 "none (every investigational item scored <= 0)")
        L += [f"**{a['words']}** (`{f['id']}`; pool {f['pool']}, scored {f['scored']}: "
              + (f"{f['treatment']} treatment, {f['investigational']} investigational"
                 if f["treatment"] is not None else "one list, no sections") + "). "
              f"PLN: {_names((arms.get('pln') or {}).get('top'), empty)}. "
              f"Atlas v2: {_names((arms.get('atlas_v2') or {}).get('top'), 'none (the key admitted no candidate)')}. "
              f"Random: {_names((arms.get('random') or {}).get('top'))}. "
              f"Treatment section, first {TOP_N}: {_names(c.get('treatment_section'))}.", ""]
    return "\n".join(L)


def write_area_report(results: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_area_report(results), encoding="utf-8")


def write_report(results: dict, path: Path, ratings: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_report(results, ratings), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="?", default=str(EVAL_DOCS / "runs" / "fixture" / "results.json"))
    ap.add_argument("--ratings", default=None, help="a completed rating sheet (CSV or the page's JSON)")
    ap.add_argument("--out", default=None, help=f"default: REPORT.md, or {AREA_REPORT} for a run over risk areas")
    args = ap.parse_args(argv)
    results = json.loads(Path(args.results).read_text(encoding="utf-8"))
    if results.get("by_area"):
        if args.ratings:
            ap.error("--ratings is read into REPORT.md, the cardiovascular run's report; the per-area report has no "
                     "ratings section")
        args.out = args.out or str(EVAL_DOCS / AREA_REPORT)
        write_area_report(results, Path(args.out))
        print(f"wrote {args.out}")
        return 0
    args.out = args.out or str(EVAL_DOCS / "REPORT.md")
    ratings = None
    if args.ratings:
        from .packet import read_ratings, unblind_ratings
        key = json.loads((EVAL_DOCS / results["key_file"]).read_text(encoding="utf-8"))  # absolute paths survive /
        conditions = {c["case"]["case_id"]: c["case"]["request"]["disease"] for c in results["cases"]}
        ratings = unblind_ratings(read_ratings(Path(args.ratings)), key, conditions)
    write_report(results, Path(args.out), ratings)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

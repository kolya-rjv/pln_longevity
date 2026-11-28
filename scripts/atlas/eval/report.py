"""REPORT.md from a run's results.json.

    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.report docs/atlas_pln/eval/runs/fixture/results.json
    ... --ratings completed_sheet.csv   # adds the unblinded clinician tallies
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


def _drugage_sentence(cases: list[dict]) -> str:
    """What the harness checked about the DrugAge rows the two arms read; claims sameness only when checked."""
    checks = [c.get("drugage") for c in cases]
    if not checks or any(x is None for x in checks):
        return ("The DrugAge rows of the two arms were not checked in this run (results without a drugage check), "
                "so this report makes no claim that both arms saw the same animal evidence.")
    sources = sorted({_repo_rel(x.get("source")) for x in checks})
    statuses = sorted({x.get("status") for x in checks})
    if statuses == ["checked"] and len(sources) == 1:
        x = checks[0]
        return (f"Both arms read DrugAge from the same file, `{sources[0]}` (sha256 {str(x.get('sha256'))[:12]}..., read "
                f"via {x.get('via')}): in every case the ranker's reported row count equals the rows the baseline matched "
                "for the pool, and every DrugAge row the ranker cites is in that file. Human evidence and the other "
                "features are read from the same KB files, approximated as listed below.")
    if statuses == ["no DrugAge rows"]:
        return "The ranker loaded no DrugAge rows, and the baseline used none either."
    return ("Both arms read DrugAge from " + ", ".join(f"`{s}`" for s in sources) + "; checks: "
            + "; ".join(sorted({f"{x.get('status')}: {x.get('detail')}" for x in checks}))
            + ". Where a row count differs, the arms may not have seen the same animal evidence.")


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


def write_report(results: dict, path: Path, ratings: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_report(results, ratings), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="?", default=str(EVAL_DOCS / "runs" / "fixture" / "results.json"))
    ap.add_argument("--ratings", default=None, help="a completed rating sheet (CSV or the page's JSON)")
    ap.add_argument("--out", default=str(EVAL_DOCS / "REPORT.md"))
    args = ap.parse_args(argv)
    results = json.loads(Path(args.results).read_text(encoding="utf-8"))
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

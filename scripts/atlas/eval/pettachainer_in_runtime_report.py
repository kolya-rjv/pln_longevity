"""docs/pettachainer_spike/IN_RUNTIME.md from docs/pettachainer_spike/in_runtime.json.

`render(results)` is the whole page. The sentences are fixed text; every figure is read from the stored results
(scripts/atlas/eval/pettachainer_in_runtime.py writes them). A sentence that depends on a figure is written only after
the figure has been checked, and `render` raises if the stored results no longer say what the sentence says.
"""
from __future__ import annotations

from typing import Any, Optional


class ReportError(RuntimeError):
    """The stored results do not support a sentence of the report."""


def _need(condition: bool, what: str) -> None:
    if not condition:
        raise ReportError(f"the stored results no longer support the report: {what}")


def _tv(pair: Optional[list]) -> str:
    return "none" if pair is None else f"({pair[0]:.6f}, {pair[1]:.6f})"


def _small(x: Optional[float]) -> str:
    if x is None:
        return "n/a"
    return "0" if x == 0 else f"{x:.0e}".replace("e-0", "e-").replace("e-", " × 10^-") if x < 1e-3 else f"{x:.4f}"


def _s(x: float, places: int = 1) -> str:
    return f"{x:.{places}f}"


def _how(counts: dict) -> str:
    return ", ".join(f"{h}: {n}" for h, n in counts.items()) if counts else "none"


def _table(header: list[str], rows: list[list[Any]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return out


def _paired(rows_800: list[dict], rows_1: list[dict]) -> list[tuple[dict, dict]]:
    _need(len(rows_800) == len(rows_1) and all(a["group"] == b["group"] for a, b in zip(rows_800, rows_1)),
          "the rows at k = 800 and k = 1 are the same questions")
    return list(zip(rows_800, rows_1))


def _comparison_table(pairs: list[tuple[dict, dict]], tolerance: float, first: str = "What was asked") -> list[str]:
    """One row per question: both rule sets at both k, the largest difference, and whether the pages' saved answer agrees."""
    any_saved = any("saved" in a or "saved" in b for a, b in pairs)
    header = [first, "Port, k = 800", "Chainer, k = 800", "Port, k = 1", "Chainer, k = 1", "Largest difference"]
    if any_saved:
        header.append("Saved answer")
    rows = []
    for a, b in pairs:
        worst = max(a["difference"], b["difference"])
        what = a["what"] if a["what"] == b["what"] else f"{a['what']} (k = 800); {b['what']} (k = 1)"
        row = [what, _tv(a["port"]), _tv(a["chainer"]), _tv(b["port"]), _tv(b["chainer"]),
               _small(worst) if worst <= tolerance else f"**{_small(worst)}**"]
        if any_saved:
            saved = [r["saved_difference"] for r in (a, b) if "saved" in r]
            row.append("" if not saved else ("same" if max(saved) <= tolerance else f"differs by {_small(max(saved))}"))
        rows.append(row)
    return _table(header, rows)


def _grouped(pairs: list[tuple[dict, dict]], tolerance: float) -> list[str]:
    out: list[str] = []
    groups: list[str] = []
    for a, _ in pairs:
        if a["group"] not in groups:
            groups.append(a["group"])
    for group in groups:
        out += [f"**{group}.**", ""]
        out += _comparison_table([(a, b) for a, b in pairs if a["group"] == group], tolerance)
        out.append("")
    return out


def render(results: dict) -> str:
    tolerance = 0.5 * 10 ** -results["decimals"]
    pins, installed, defaults = results["pins"], results["installed"], results["defaults"]
    timings = results["timings"]
    requests = {r["k"]: r for r in results["request"]}
    _need(set(requests) == {800, 1}, "one whole request per k")
    chainer_sha, petta_sha, ours = pins["PETTACHAINER_SHA"], pins["PETTACHAINER_PETTA_SHA"], results["service_petta"]

    # ── what the sentences below claim, checked first ──
    spike = _paired([r for r in results["spike"] if r["k"] == 800], [r for r in results["spike"] if r["k"] == 1])
    pages = {name: _paired(results[name]["800"]["rows"], results[name]["1"]["rows"]) for name in ("rosuvastatin", "rapamycin")}
    probes = _paired([r for r in results["probes"] if r["k"] == 800], [r for r in results["probes"] if r["k"] == 1])
    agreeing = [r for pair in spike + pages["rosuvastatin"] + pages["rapamycin"] for r in pair]
    _need(all(r["difference"] <= tolerance for r in agreeing), "every spike and page row agrees")
    _need(all(r["saved_difference"] <= tolerance for r in agreeing if "saved" in r), "the saved answers are reproduced")
    differing = [(a, b) for a, b in probes if max(a["difference"], b["difference"]) > tolerance]
    _need(bool(differing) and all(r["port"][1] == 1.0 and r["chainer"][1] == 0.9999 for pair in differing for r in pair),
          "the only probes that differ are a computed confidence of 1 reported as 0.9999")
    _need(all(r["over_tolerance"] == 0 for r in results["random"]), "no random case differs")
    for r in requests.values():
        _need(r["over_tolerance"] == 0 and r["same_order"] and r["errors"] == {"port": 0, "chainer": 0},
              "the whole request agrees")
    page_scores = [results[name][k][key]["score"]["difference"] for name in ("rosuvastatin", "rapamycin") for k in ("800", "1")
                   for key in ("item", "item_from_counts") if results[name][k].get(key)]
    numbers = (len(agreeing) + len(page_scores) + sum(r["numbers_compared"] for r in requests.values())
               + sum(r["routes"] + r["revisions"] for r in results["random"]))
    largest = max([r["difference"] for r in agreeing] + page_scores + [r["worst"]["difference"] for r in requests.values()]
                  + [r["worst"]["difference"] for r in results["random"]] + [r["score_worst"] for r in requests.values()])
    _need(largest <= 1e-12, "the largest difference outside the documented one is floating-point noise")
    known = max(max(a["difference"], b["difference"]) for a, b in differing)
    r800, r1 = requests[800], requests[1]
    _need(r800["items"] == r1["items"] and r800["routes"] == r1["routes"], "the two requests are the same request")
    extra = {k: requests[k]["seconds_pettachainer"] - requests[k]["seconds_beta_variance"] for k in (800, 1)}
    whole = {k: requests[k]["whole_items"] for k in (800, 1)}
    growth = timings["growth"]
    rss = max(r800["process"]["peak_rss_mb"], r1["process"]["peak_rss_mb"], timings["peak_rss_mb_recycled"])

    L: list[str] = []
    add = L.append
    add("# PeTTaChainer inside the service")
    add("")
    add("<!-- GENERATED by scripts/atlas/eval/pettachainer_in_runtime.py (`build`) from in_runtime.json. Do not edit by hand. -->")
    add("")
    add(f"Item F4 of the action points. Run on {results['run_on']}.")
    add("")
    add("The Atlas tab offers a rule set called \"PeTTaChainer formulas\" (`beta_variance`). It is our Python port of "
        "formulas read in Roman Treutlein's PeTTaChainer. The chainer itself was never part of the service; a spike on "
        "11 December ran it on four cases from the command line ([RESULTS.md](RESULTS.md)). This report is about running "
        "the chainer itself from the service on the routes our ranker records, and about what the comparison with the "
        "port shows.")
    add("")
    add("Terms. A truth value is (strength, confidence). `k` is the number of observations that gives confidence 0.5. "
        "\"The port\" is `beta_variance` in `pln_chat/core/tv_policy.py`. \"The chainer\" is PeTTaChainer, run in a "
        "child process by `pln_chat/core/pettachainer_runtime.py`. \"Our engine\" is the service's own PeTTa with our "
        "chainer on lib_pln. A route is the chain of links from a compound to a disease that our ranker recorded.")
    add("")
    add("## Result")
    add("")
    add(f"1. **It runs.** `POST /atlas/rank` with `\"tv_policy\": \"pettachainer\"` has every recorded route and every "
        f"revision valued by PeTTaChainer at commit `{chainer_sha[:7]}`. The default is unchanged, the Atlas tab does not "
        f"offer it, and a server without the install answers 503 `tv_policy_unavailable` and says what to run.")
    add(f"2. **The two PeTTas run side by side.** Ours is at `{ours[:7]}`, the chainer needs `{petta_sha[:7]}`. They "
        f"cannot share a process and do not have to: the chainer is a separate interpreter started for the request and "
        f"killed at a deadline.")
    add(f"3. **The port is exact.** {numbers:,} pairs of answers were compared to {results['decimals']} decimals at "
        f"k = 800 and k = 1: the spike's four cases, every route, revision and side of the rosuvastatin and rapamycin "
        f"pages, {results['random'][0]['routes'] + results['random'][0]['revisions']} random routes and revisions per k, "
        f"and a whole request ({r800['items']} candidates, {r800['routes']} routes). Outside the one case below the "
        f"largest difference is {_small(largest)}, which is rounding in the last bit. The two rule sets put the "
        f"{r800['items']} candidates in the same order.")
    add(f"4. **One difference.** When the chainer computes a confidence of exactly 1 it reports 0.9999; the port says 1. "
        f"It needs every input to be certain. No number of the whole request is affected.")
    add(f"5. **Cost.** The request took {_s(r800['seconds_pettachainer'])} s with the chainer against "
        f"{_s(r800['seconds_beta_variance'])} s with the port at k = 800 "
        f"({_s(r1['seconds_pettachainer'])} s against {_s(r1['seconds_beta_variance'])} s at k = 1). "
        f"Loading the chainer takes {_s(timings['start_warm_seconds'])} s, or {_s(timings['start_cold_seconds'], 0)} s the "
        f"first time after an install that did not fill its cache.")
    add(f"6. **What this makes true.** \"Each route's truth value and each revision is computed by PeTTaChainer's own "
        f"code\" is now true behind the flag. \"The system uses Roman's inference\" is still not: our chainer finds the "
        f"routes, and the evidence units, the choice between the best route and the merged conclusion, the human nulls "
        f"and the score are ours. Given a candidate's routes as one knowledge base, the chainer reaches a different "
        f"conclusion for {whole[800]['items_that_differ']} of the {whole[800]['items_with_a_side_of_several_routes']} "
        f"candidates that have several routes on a side (k = 800).")
    add("")
    add("## Pins")
    add("")
    L.extend(_table(["What", "Commit or version", "Where from"], [
        ["PeTTaChainer", f"`{chainer_sha}`", f"`{pins['PETTACHAINER_REPO'].replace('https://', '')}`, branch `master`"],
        ["The PeTTa it runs on", f"`{petta_sha}`", f"`{pins['PETTACHAINER_PETTA_REPO'].replace('https://', '')}`, branch "
                                                  f"`pr/compact-datatypes`"],
        ["Our engine's PeTTa, unchanged", f"`{ours}`", "`github.com/trueagi-io/PeTTa`, `scripts/setup_petta.sh`"],
        ["uv, which builds the chainer's environment", installed.get("UV", "?"), "PyPI"],
        ["The chainer's Python", installed.get("PYTHON", "?"), "downloaded by uv, as PeTTaChainer's lock file asks"],
        ["janus-swi in that environment", installed.get("JANUS_SWI", "?"), "built from source against `swipl`"],
        ["SWI-Prolog", installed.get("SWIPL", "?").replace("SWI-Prolog version ", ""), "the machine's, shared by both engines"],
    ]))
    add("")
    add("The pins are in `scripts/pettachainer.pins`; `scripts/setup_pettachainer.sh` installs them and the service "
        "refuses an install at any other commit. Both are the commits the spike used. PeTTaChainer's `master` was still "
        "at this commit on 19 December 2026. Its lock file records PeTTa only as the path `../../PeTTa`, with no commit, "
        "so the PeTTa pin is ours and not Roman's. That branch is the head of pull request 293 on `trueagi-io/PeTTa`, "
        "which was not merged on 19 December 2026. Our own PeTTa is an ancestor of it, 25 commits behind.")
    add("")
    add("## How it runs")
    add("")
    add("**Install.** `bash scripts/setup_pettachainer.sh` clones both repositories at the pinned commits into "
        "`.petta_chainer/` (git-ignored), builds the chainer's own Python environment from its lock file with uv, loads "
        "the chainer once to fill its load cache, and writes `.petta_chainer/INSTALLED`. Nothing lands outside that "
        "directory, and the script refuses to install inside `.petta/`, our engine's directory. It needs `git`, `swipl` "
        "and a C compiler, and network access to GitHub and PyPI.")
    add("")
    add("**Two engines, never one process.** The chainer needs another PeTTa, another Python (3.10 against our 3.12) "
        "and its own janus-swi. Two packages called `petta` and two sets of Prolog files cannot be loaded into one "
        "interpreter, so nothing of the chainer is imported by the service. With the policy, a request runs three "
        "processes: the service's worker; the forked child that holds our engine, as for every request; and, started "
        "from that child, the chainer's interpreter running `pln_chat/core/pettachainer_driver.py`. The last two talk "
        "over a pipe, one JSON line per knowledge base.")
    add("")
    add("**What the chainer is given.** One knowledge base per route and one per revision:")
    add("")
    add("- the premise as the fact `(S0)` with `(STV 1.0 1.0)`;")
    add("- link i with truth value (s, c) as the rule `(Implication (S<i-1>) (S<i>))` with `(STV s c)`, or with both "
        "sides, `(CTV (STV s c) (STV s' c'))`, when the link states its \"without\" side (a two-arm trial);")
    add("- the question `(: $prf (S<n>) $tv)`; the answer for each statement on the way is kept as that link's step;")
    add("- for a revision, the two conclusions as two facts on one statement under two proof names.")
    add("")
    add("These are the spike's assumptions and the ones the port makes. The names are generated and only numbers are "
        "written into the text, so no node name or other text of a request reaches the chainer. The contract's read-out "
        "(`pln_chat/core/atlas_tv.py`) is then applied to the chainer's numbers exactly as to any other rule set's.")
    add("")
    add("**Deadlines.** Every call has one. A call that does not answer in time gets the chainer's whole process group "
        "killed, and the policy then fails at once for every later route instead of starting another process; the "
        "request is answered 504 `tv_policy_failed` (502 if the process died), never with half a ranking. The process "
        "also exits by itself when its parent is gone, and has a kernel CPU limit.")
    add("")
    L.extend(_table(["Environment variable", "Default", "What it bounds"], [
        ["`PETTACHAINER_HOME`", "`<repo>/.petta_chainer`", "where the install is"],
        ["`PETTACHAINER_CALL_TIMEOUT_SECONDS`", f"{defaults['call_timeout_s']:g}", "one route or one revision"],
        ["`PETTACHAINER_START_TIMEOUT_SECONDS`", f"{defaults['start_timeout_s']:g}", "loading the chainer"],
        ["`PETTACHAINER_BUDGET_SECONDS`", f"{defaults['budget_s']:g}", "all the calls and starts of one request"],
        ["`PETTACHAINER_RECYCLE_AFTER`", f"{defaults['recycle_after']}", "knowledge bases one process holds before it is "
                                                                          "replaced (see \"Time per request\")"],
    ]))
    add("")
    add("They are read once, in the service's own process, because the chainer is started from our engine's child, "
        "whose environment has been cut down to an allowlist. The chainer's process gets `PATH`, the locale and the "
        "library path variables and nothing else: no API key reaches it.")
    add("")
    add("**The guard.** `tv_policy` is `legacy` unless a request says otherwise. `pettachainer` is accepted by the API "
        "and by `core.tv_policy.get_policy`, is not in the list the Atlas tab's dropdown is built from, and is imported "
        "only when asked for. Without the install, with an unfinished one, or with one at another commit, asking for it "
        "raises `TvPolicyUnavailable` with the reason and the command to run; `/atlas/rank` answers 503 "
        "`tv_policy_unavailable`. It never falls back to the port.")
    add("")
    add("## Comparison")
    add("")
    add(f"In every table a pair is (strength, confidence) to {results['decimals']} decimals. \"Largest difference\" is the "
        f"largest absolute difference between the port and the chainer in either number at either k; a difference above "
        f"{_small(tolerance)} is in bold. \"Saved answer\" says whether the chainer in the service returned what the spike "
        f"or the example pages had saved from the chainer's command line.")
    add("")
    add("### The spike's four cases")
    add("")
    L.extend(_comparison_table(spike, tolerance, "Case"))
    add("")
    add("No difference. The chainer in the service returns exactly what it returned from the command line on "
        "11 December.")
    add("")
    add("### The rosuvastatin page")
    add("")
    add("From the recorded response behind [rosuvastatin.md](../pln_examples/rosuvastatin.md). The first table is the "
        "item as the ranker's read-out values it under each rule set: its four counted routes, then the protective side.")
    add("")
    L.extend(_grouped(pages["rosuvastatin"], tolerance))
    two = results["rosuvastatin"]["800"]["two_arm"]
    scores = results["rosuvastatin"]["800"]["item"]["score"], results["rosuvastatin"]["1"]["item"]["score"]
    add(f"The score is {scores[0]['chainer']:.6f} under both rule sets at both k. The trial link decides it: a single "
        f"link from a certain premise comes back unchanged from every rule set, so k and the route through LDL play no "
        f"part. With `tv_two_sided` no link of this item is valued from counts "
        f"({results['rosuvastatin']['800']['item_from_counts']['links_from_counts']} links replaced), because JUPITER's "
        f"abstract does not state both arms; the two-arm rule in the last table is the page's illustration, PMID "
        f"{two['pmid']} ({two['compound'].lower()}: {two['with']['events']:,} events among {two['with']['n']:,}, against "
        f"{two['without']['events']:,} among {two['without']['n']:,}).")
    add("")
    add("### The rapamycin page")
    add("")
    add("From the recorded response behind [rapamycin.md](../pln_examples/rapamycin.md): one route of three links from "
        "animal lifespan to human mortality.")
    add("")
    L.extend(_grouped(pages["rapamycin"], tolerance))
    rs = results["rapamycin"]["800"]["item"]["score"], results["rapamycin"]["1"]["item"]["score"]
    add(f"The score is {rs[0]['chainer']:.6f} at k = 800 and {rs[1]['chainer']:.6f} at k = 1 under both rule sets. The "
        f"fold is {results['rapamycin']['800']['fold_papers']} papers revised one after another through the chainer, "
        f"{results['rapamycin']['800']['fold_papers'] - 1} calls. The last table is the chainer with every conclusion "
        f"declared complete (`set-complete-predicate`), beside the port with its \"without\" side set to (0.0, 0.0): the "
        f"two are the same, so that declaration means \"the unknown side is centred on 0, still with no evidence\".")
    add("")
    add("### A whole request")
    add("")
    req = r800["request"]
    add(f"The pages' request (`{req['disease']}`, sex {req['sex']}, {', '.join(req['pc_groups'])}, {req['risk_window']} "
        f"window) for the whole candidate pool, asked of the ranker once with `tv_policy` `beta_variance` and once with "
        f"`pettachainer`, at each k. Compared per candidate: every route, both sides (best route, merged conclusion, the "
        f"side as read out, and the same with human nulls merged in), and the score.")
    add("")
    L.extend(_table(["", "k = 800", "k = 1"], [
        ["Candidates ranked", r800["items"], r1["items"]],
        ["Routes valued", r800["routes"], r1["routes"]],
        ["of them with one, two, three links", ", ".join(str(r800["routes_by_links"].get(h, 0)) for h in ("1", "2", "3")),
         ", ".join(str(r1["routes_by_links"].get(h, 0)) for h in ("1", "2", "3"))],
        ["Pairs of truth values compared", r800["numbers_compared"], r1["numbers_compared"]],
        [f"Pairs that differ by more than {_small(tolerance)}", r800["over_tolerance"], r1["over_tolerance"]],
        ["Largest difference in a truth value", _small(r800["worst"]["difference"]), _small(r1["worst"]["difference"])],
        ["Largest difference in a score", _small(r800["score_worst"]), _small(r1["score_worst"])],
        ["Same order of the candidates", "yes" if r800["same_order"] else "no", "yes" if r1["same_order"] else "no"],
        ["First three under the rule set", ", ".join(r800["first"]), ", ".join(r1["first"])],
        ["Calls to the chainer", r800["process"]["calls"], r1["process"]["calls"]],
        ["Candidates the chainer could not value", r800["errors"]["chainer"], r1["errors"]["chainer"]],
    ]))
    add("")
    add(f"There are fewer calls than routes because a route or a pair that was already asked is not asked again: many "
        f"candidates share the same link values. The knowledge-base version of the run is `{r800['kb_version'][:12]}`.")
    add("")
    add("### Probes at the edges of the formulas")
    add("")
    add("Inputs chosen to hit the guards in the formulas: certain values, no evidence, strengths of 0 and 1, an "
        "uncertain or false premise, rules stated on both sides.")
    add("")
    L.extend(_grouped(probes, tolerance))
    add("### Random routes and revisions")
    add("")
    L.extend(_table(["k", "Routes of one to four links", "Revisions", f"Differ by more than {_small(tolerance)}", "Largest difference"],
                    [[r["k"], r["routes"], r["revisions"], r["over_tolerance"], _small(r["worst"]["difference"])]
                     for r in results["random"]]))
    add("")
    add("Strengths and confidences drawn uniformly, to four decimals, with a fixed seed per k.")
    add("")
    add("## What does not match")
    add("")
    add("### A computed certainty comes back as 0.9999")
    add("")
    add(f"The only difference between the port and the chainer in all of the above, {_small(known)} in the confidence. "
        f"It shows in {len(differing)} probes:")
    add("")
    L.extend(_table(["Probe", "Port", "Chainer"], [[a["what"], _tv(a["port"]), _tv(a["chainer"])] for a, _ in differing]))
    add("")
    add("The formulas agree: PeTTaChainer's `merge-stv-fields` returns confidence 1.0 for two certain values, as the port "
        "does. The 0.9999 is applied afterwards, where an answer is read out. `public-tv` in "
        "`pettachainer/metta/runtime/fact_reads/selection.metta` (lines 48 to 55) replaces a confidence of 1 or more by "
        "0.9999 whenever the answer was computed rather than read from a stored fact; its comment calls 0.9999 \"the "
        "zero-variance confidence\" of the chainer's event-node contract. A stored fact that is only read keeps its 1.0, "
        "and a certain value revised with an uncertain one keeps its 1.0 as well (first row of the revision probes).")
    add("")
    add("For our data this needs a route whose premise and every link are certain, or two certain conclusions revised. "
        "A route that has a one-sided link after its first is never certain, because the unknown side takes part. No "
        "pair of the whole request differs, so no route of the cardiovascular pool is affected today. We did not change "
        "the port: 1.0 is what the formula file says, and the policy `pettachainer` now gives the chainer's own answer.")
    add("")
    add("### The chainer returns no variance")
    add("")
    add("The port reports the variance of each route's strength (`variance` in a `tv_policy` block). The chainer returns "
        "a strength and a confidence only, so that field is absent under `pettachainer`. Nothing in the read-out uses it.")
    add("")
    add("### What the chainer does with a whole item")
    add("")
    add("The policy gives the chainer one route at a time, and applies our read-out to its answers. That is the only way "
        "to compare rule sets on the same routes. It is not what PeTTaChainer does when a candidate's routes are in one "
        "knowledge base: there it decides itself how the routes combine. The pages already show this from the command "
        "line; here the same cases were run through the service's runtime, and they return the saved answers.")
    add("")
    rows = []
    for name in ("rosuvastatin", "rapamycin"):
        w800, w1 = results[name]["800"]["whole_item"], results[name]["1"]["whole_item"]
        for a, b in zip(w800["cases"], w1["cases"]):
            _need(a["saved_difference"] is not None and max(a["saved_difference"], b["saved_difference"]) <= tolerance,
                  f"the whole-item case {a['case']} returns the page's saved answer")
            rows.append([f"{name}: {a['what']} (`{a['case']}`)", _tv(a["chainer"]), _tv(b["chainer"]),
                         a["how"] if a["how"] == b["how"] else f"{a['how']} / {b['how']}"])
        rows.append([f"{name}: **the policy's read-out of the same routes**", _tv(w800["read_out"]), _tv(w1["read_out"]),
                     w800["read_out_rule"].replace("_", " ")])
    L.extend(_table(["Knowledge base", "Chainer, k = 800", "Chainer, k = 1", "How it was reached"], rows))
    add("")
    add("\"How it was reached\" is the head of the chainer's proof. `by`: a rule applied to its premise. "
        "`merge/revision`: two conclusions revised by adding their observation counts. `specializes`: a direct rule "
        "takes precedence over a route from the same premise, which serves only as its prior. `conditioned`: the chainer "
        "splits on a statement in the middle. For rosuvastatin the chainer revises the trial link with the approval "
        "link, which our ranker never does because both rest on the same trial, and it lets the direct links override "
        "the LDL routes. For rapamycin there is one route, so there is nothing to combine and the answers are the same.")
    add("")
    add("The same over the whole request: for every candidate, the counted routes of each side were written into one "
        "knowledge base ending at one statement, and the chainer was asked once. A side with a single route is the same "
        "knowledge base either way and was not asked again.")
    add("")
    w8, w1_ = whole[800], whole[1]
    L.extend(_table(["", "k = 800", "k = 1"], [
        ["Candidates", w8["items"], w1_["items"]],
        ["Candidates with several routes on a side", w8["items_with_a_side_of_several_routes"], w1_["items_with_a_side_of_several_routes"]],
        ["Sides asked as one knowledge base", w8["sides_asked"], w1_["sides_asked"]],
        ["Sides the chainer did not answer in time or refused", len(w8["failed"]), len(w1_["failed"])],
        ["How the chainer reached its answer (sides)", _how(w8["how"]), _how(w1_["how"])],
        [f"Candidates whose conclusion differs from the read-out's by more than {_small(tolerance)}", w8["items_that_differ"],
         w1_["items_that_differ"]],
        ["Sides where the chainer's answer is our merged conclusion of the same routes", _how(w8["same_as_our_merged_conclusion"]),
         _how(w1_["same_as_our_merged_conclusion"])],
        ["Agreement of the two orders (Kendall tau; 1 is the same order)", f"{w8['kendall_tau']:.4f}", f"{w1_['kendall_tau']:.4f}"],
        ["Top 10 by the read-out", ", ".join(w8["top10_read_out"]), ", ".join(w1_["top10_read_out"])],
        ["Top 10 by the whole knowledge bases", ", ".join(w8["top10_whole"]), ", ".join(w1_["top10_whole"])],
    ]))
    add("")
    revised, fewer, same = (w8["how"].get("merge/revision", 0), w8["our_merge_counts_fewer_routes"].get("merge/revision", 0),
                            w8["same_as_our_merged_conclusion"].get("merge/revision", 0))
    _need(all(w["how"].get("merge/revision", 0) == revised and w["our_merge_counts_fewer_routes"].get("merge/revision", 0) == fewer
              and w["same_as_our_merged_conclusion"].get("merge/revision", 0) == same for w in (w8, w1_)),
          "the sides the chainer revised are the same at both k")
    _need(same == revised - fewer, "the chainer's revision equals our merge exactly where our merge uses every route")
    add(f"Why a revision by the chainer is not our merged conclusion. On {revised} sides the chainer revised: it added the "
        f"observation counts of every route. Our merge counts routes that rest on the same study once, and the chainer "
        f"was not told which rules share a study. On {fewer} of the {revised} sides our merge therefore used fewer routes "
        f"than the side has (typically an approval record filed at the disease and again at its subtypes); on the other "
        f"{same} it used them all, and there the two answers are the same.")
    add("")
    for k, w in ((800, w8), (1, w1_)):
        if not w["largest"]:
            continue
        add(f"**The largest changes of score at k = {k}.**")
        add("")
        body = []
        for row in w["largest"]:
            side = "protective" if "protective" in row else "harmful"
            s = row[side]
            body.append([row["name"], side, s["routes"], row["nulls"],
                         f"{_tv(s['read_out'])}, {s['read_out_rule'].replace('_', ' ')}",
                         f"{_tv(s['whole'])}, {s['how']}", f"{row['score_read_out']:.4f}", f"{row['score_whole']:.4f}"])
        L.extend(_table(["Candidate", "Side shown", "Routes", "Human nulls", "Read-out of the chainer's route values",
                         "Chainer, one knowledge base", "Score, read-out", "Score, whole"], body))
        add("")
    add("How to read this. The score from whole knowledge bases is strength times confidence of the chainer's protective "
        "conclusion minus the same for the harmful one. It leaves out the human nulls and it cannot know which routes "
        "share a study, because the chainer was told neither; the read-out column has both, so a candidate with nulls "
        "differs for that reason too. So this is not a proposal for a ranking. It measures how "
        "far \"each route valued by the chainer\" is from \"the chainer left to combine the routes\", which is the gap "
        "between what the flag does and what \"uses Roman's inference\" would mean.")
    add("")
    add("### What the route-by-route use never exercises")
    add("")
    add("- **Base rates.** A knowledge base that holds one route has no other facts about its statements, so the chainer "
        "never infers a \"without\" side from base rates (check D of the spike) and `bayes-shrink` never applies.")
    add("- **Reading a rule backwards**, and the odds and noisy-OR ways of combining: not reached by a chain of rules "
        "from one premise.")
    add("- **The search.** The questions need a handful of steps; the budget of "
        f"{defaults['steps']} steps per question was never the limit (check G of the spike).")
    add("")
    add("## Time per request")
    add("")
    L.extend(_table(["", "k = 800", "k = 1"], [
        ["Request with `tv_policy: beta_variance`, seconds", _s(r800["seconds_beta_variance"], 2), _s(r1["seconds_beta_variance"], 2)],
        ["Request with `tv_policy: pettachainer`, seconds", _s(r800["seconds_pettachainer"], 2), _s(r1["seconds_pettachainer"], 2)],
        ["Added by the chainer, seconds", _s(extra[800], 2), _s(extra[1], 2)],
        ["of which starting its process", _s(r800["process"]["start_seconds"], 2), _s(r1["process"]["start_seconds"], 2)],
        ["of which its calls", _s(r800["process"]["wall_seconds"], 2), _s(r1["process"]["wall_seconds"], 2)],
        ["Calls", r800["process"]["calls"], r1["process"]["calls"]],
        ["Chainer processes used", r800["process"]["processes"], r1["process"]["processes"]],
        ["Largest resident memory of a chainer process, MB", r800["process"]["peak_rss_mb"], r1["process"]["peak_rss_mb"]],
    ]))
    add("")
    add(f"The requests were timed one at a time on the development Mac. Each time is a whole call of the ranker, "
        f"including starting our engine's child and loading our knowledge base; the engine reports "
        f"{_s(r800['engine_seconds'], 1)} s for its own steps, from reading the facts to the read-out. What is left of "
        f"the added time after the start and the calls is the spread between two runs of the same request.")
    add("")
    add("**The parts.**")
    add("")
    L.extend(_table(["", "Seconds"], [
        ["Loading the chainer, with its load cache (every request)", _s(timings["start_warm_seconds"], 2)],
        ["Loading the chainer with an empty cache (once, at install)", _s(timings["start_cold_seconds"], 1)],
        ["A two-link route in a fresh process", f"{growth[0]['route_ms'] / 1000:.3f}"],
        ["A revision in a fresh process", f"{growth[0]['revision_ms'] / 1000:.3f}"],
    ]))
    add("")
    add("**The chainer slows down as its process holds more knowledge bases.** The same two-link route, asked again and "
        "again in one process, each time in a new knowledge base:")
    add("")
    L.extend(_table(["Knowledge bases already in the process", "The route, ms", "A revision, ms"],
                    [[g["knowledge_bases_held"], f"{g['route_ms']:.0f}", f"{g['revision_ms']:.1f}"] for g in growth]))
    add("")
    rec = timings["recycled_300_routes"]
    per_kb = (growth[-1]["route_ms"] - growth[0]["route_ms"]) / (growth[-1]["knowledge_bases_held"] - growth[0]["knowledge_bases_held"])
    add(f"About {per_kb:.2f} ms more per route for every knowledge base held. The time goes into adding statements, not "
        f"into the query, and it does not depend on what the statements are called. PeTTaChainer has no call that drops "
        f"a knowledge base. So the runtime replaces the process after {defaults['recycle_after']} knowledge bases: with "
        f"that, 300 routes took {_s(rec['seconds'])} s in {rec['processes']} processes, of which "
        f"{_s(rec['start_seconds'])} s were starts. Memory stayed at {timings['peak_rss_mb_recycled']:.0f} MB per process "
        f"({timings['peak_rss_mb_after_400']:.0f} MB after 400 knowledge bases without replacing).")
    add("")
    add("## Limits, and what was not done")
    add("")
    add("- **Not run on Linux.** Everything here ran on the development Mac (arm64, Homebrew SWI-Prolog). On Linux our "
        "engine's child sets a limit on its address space (`RLIMIT_AS`, `PETTA_MEMORY_LIMIT_MB`), and the chainer's "
        "process, started from that child, inherits it. Whether SWI-Prolog and the chainer start under that limit was "
        "not tested. If they do not, the fix is to start the chainer from the worker instead of from the engine's "
        "child, which means applying the policy after the engine's child has returned.")
    add(f"- **Memory is not in the deploy arithmetic.** A request with this policy holds one more process, {rss:.0f} MB "
        f"at most in these runs. The engine child's memory watchdog does not watch it.")
    add("- **One request, one chainer.** Nothing is shared between requests: each pays the start. A process kept warm "
        "between requests would save it, and would need the slow-down above solved first.")
    add("- **One k per process.** k is one setting for a whole chainer process, so a request has one k, as now.")
    add("- **The Atlas tab is unchanged.** Its dropdown still offers the port under the label \"PeTTaChainer formulas\". "
        "Offering the real chainer there is one entry in `atlas_tab.POLICIES` (and in the test that pins that list), "
        "and a decision for the owners.")
    add("- **PeTTaChainer's own test suite was not re-run** for this install; the spike ran it at the same two commits "
        "(164 of 164 files passed).")
    add("- **The full test suite of the service was not run**, as the action points ask. The tests run are listed under "
        "\"Reproduce\".")
    add("")
    add("## Proposed deploy changes (none made)")
    add("")
    add("No file under `deploy/` was changed. To have the policy on the deployed server:")
    add("")
    add("1. **Dockerfile.** In the application stage, which already has `git`, run `bash scripts/setup_pettachainer.sh` "
        "with `PETTACHAINER_HOME=/app/.petta_chainer` after `scripts/setup_petta.sh`. It needs the C toolchain of the "
        "Python stage, because uv builds janus-swi from source, and it downloads CPython 3.10 and uv at build time, "
        "which the image's reproducibility notes should record. Copy `/app/.petta_chainer` into the runtime image "
        "without `bootstrap/` (uv itself) and `cache/uv`, which only the build needs.")
    add("2. **The load cache must be filled at build time** (the setup script does it) and readable by uid 10001. The "
        "runtime user cannot write there; whether PeTTa then only reads the cache or fails was not tested.")
    add(f"3. **Memory.** Add the chainer's process ({rss:.0f} MB at most here, {timings['peak_rss_mb_after_400']:.0f} MB "
        f"when a process was kept for 400 knowledge bases), with headroom, per concurrent query slot to the `mem_limit` "
        f"arithmetic in `deploy/docker-compose.yml` and `deploy/README.md`, if the policy may be asked for.")
    add("4. **`deploy/linux_memory_test.sh`** should gain one check: a request with the policy under the address-space "
        "limit (the first item under \"Limits\").")
    add("5. **Nothing to switch off.** A server without the install refuses the policy by itself, so not installing it "
        "is the off switch.")
    add("")
    add("## Reproduce")
    add("")
    add("```sh")
    add("bash scripts/setup_pettachainer.sh                                   # once; a few minutes")
    add(".venv/bin/python -m scripts.atlas.eval.pettachainer_in_runtime run   # needs our engine too; several minutes")
    add(".venv/bin/python -m scripts.atlas.eval.pettachainer_in_runtime build # this page, from in_runtime.json")
    add(".venv/bin/python -m pytest tests/test_pettachainer_runtime.py -q")
    add("```")
    add("")
    add("`run` writes `in_runtime.json` beside this page; the timings in it change from run to run, the truth values do "
        "not. `build --check` fails if this page is not what that file gives. The tests cover the guard, what the "
        "chainer is told and the deadline without the chainer (a stand-in child), and, where the chainer is installed, "
        "the comparison of the four cases and both pages at both k. Without the install those are skipped, and "
        "`tests/test_two_sided_rules.py`, `tests/test_atlas_explain.py` and `tests/test_tv_policy.py` pass as before.")
    add("")
    add("One request by hand, with the service running:")
    add("")
    add("```sh")
    add("curl -s 127.0.0.1:7860/atlas/rank -H 'content-type: application/json' -d '{\"disease\": \"CardiovascularDisease\",")
    add("  \"sex\": \"M\", \"pc_groups\": [\"PC1M\"], \"risk_window\": \"early\", \"tv_policy\": \"pettachainer\", \"tv_k\": 800}'")
    add("```")
    add("")
    add("## Questions for Roman")
    add("")
    add("The spike's seven questions ([RESULTS.md](RESULTS.md), \"Questions for Roman\") still stand. These are new, or "
        "sharper than they were:")
    add("")
    add(f"1. **The pin.** We run PeTTaChainer `{chainer_sha[:7]}` on PeTTa `{petta_sha[:7]}` (`pr/compact-datatypes`). Is "
        f"that the PeTTa this commit is developed against? `uv.lock` records only the path. Once pull request 293 is "
        f"merged, will `master` follow `trueagi-io/PeTTa` `main`, so that one PeTTa could serve both of us?")
    add("2. **0.9999.** `public-tv` reports a computed confidence of 1 as 0.9999. Is that meant for a single certain rule "
        "applied to a certain premise, and for two certain facts revised, where `merge-stv-fields` itself returns 1.0? "
        "Should a caller treat 0.9999 as \"certain\"?")
    add("3. **One knowledge base per route.** To compare rule sets on the same routes we give the chainer each route "
        "alone and combine the answers ourselves. Is that a fair use of it? With the routes in one knowledge base it "
        "prefers a direct rule to a route (`specializes`) and conditions on middle statements. For evidence like ours, "
        "where a trial link and a biomarker route are separate lines of evidence, which did you intend?")
    add("4. **Shared evidence.** Two rules that rest on the same study (an approval and the trial behind it) are revised "
        "as if independent. Is there a way to tell the chainer that two rules share their evidence, short of merging "
        "them before it sees them?")
    add(f"5. **The slow-down.** Adding statements gets slower by about {per_kb:.2f} ms per route for every knowledge base "
        f"the process already holds, even when the knowledge bases share nothing. Is that expected? Is there a call "
        f"that drops a knowledge base, or is one process per knowledge base the intended use?")
    add("6. **The Python API.** We use `set_evidence_confidence_k`, `set_complete_predicate`, `add_atom` and "
        "`query(..., timeout_sec=0)`, and we assign `chainer.kb` to move to a fresh knowledge base, as your own "
        "timed-query worker does. Is assigning `kb` supported, or should we make one `PeTTaChainer` object per "
        "knowledge base?")
    add("7. **k.** It is one setting for a process. Is a k per knowledge base, or per query, planned?")
    add("8. **One-sided rules.** `(STV s c)` and `(CTV (STV s c) (STV 0.5 0.0))` gave the same answer in every case we "
        "tried, with nothing else stored. Is that guaranteed? And is \"complete\" meant to be the same as an unknown "
        "side centred on 0 with no evidence, which is what we measured?")
    add("")
    return "\n".join(L) + "\n"

"""The rosuvastatin page: the direct trial link, the route through LDL cholesterol, the mechanism links, how they combine.

Every figure is read from the recorded run, a study record or the chainer's saved answers, or computed from those by
`core.tv_policy`. The prose around the figures is fixed text; where a sentence depends on a figure, the builder checks
the figure first and refuses to write the sentence if it would be false.
"""
from __future__ import annotations

from typing import Any

from . import chainer
from .common import CASES, K_VALUES, read_atom
from .render import (PageError, READOUT_HEADER, RULE_HEADER, atoms_block, chainer_cells, chainer_versions, code,
                     conclusion_of, count, doi_link, links_of, link_atoms, num, pmid_of, policies, policy_name,
                     ratio_strength, readout_row, rule_rows, sentence, source_of, study_ids, study_lines, study_link,
                     study_name,
                     table, tv, tvp, valuation_cell)

NICKNAMES = {
    "Rosuvastatin>CardiovascularDisease": "the trial link: rosuvastatin lowers cardiovascular disease",
    "Rosuvastatin>CoronaryHeartDisease": "the approval link: rosuvastatin lowers coronary heart disease",
    "Rosuvastatin>Biomarker_LDLCholesterol": "rosuvastatin lowers LDL cholesterol",
    "Biomarker_LDLCholesterol>CoronaryHeartDisease": "LDL cholesterol raises coronary heart disease",
    "Biomarker_LDLCholesterol>AcuteMyocardialInfarction": "LDL cholesterol raises heart attack (acute myocardial infarction)",
    "Rosuvastatin>Gene_HMGCR": "rosuvastatin inhibits its target, the enzyme HMGCR",
    "Gene_HMGCR>Pathway_LipidMetabolism": "HMGCR drives the pathway \"lipid metabolism\"",
}

CONFIDENCE_WHY = {
    "ChEMBLIndication": "The link is an approved indication (ChEMBL phase 4). The builder files every approved indication "
                        "under this tier, on the grounds that an approval rests on a whole development programme. The "
                        "trial that grades the strength does not change the tier, and its size plays no part.",
    "PubMedRandomizedControlledTrial": "The source is one randomised trial.",
    "PubMedMendelianRandomization": "The source is human genetic evidence of a causal effect.",
    "ChEMBLMechanism": "The builder sets the tier of a drug-to-target link by the drug's highest clinical phase in ChEMBL, "
                       "and phase 4 maps to this tier.",
    "UniProtFunction": "This is the tier the builder uses for a gene's established role in a pathway.",
}


def _explain(link: dict, effect: Any, constants: dict) -> tuple[str, str]:
    """(short name of the strength rule, the sentence that derives the strength) of one link."""
    s, kind = link["strength"], link["kind"]
    half = constants["outcome_ratio_half_saturation"]["value"]
    if kind == "ChEMBLIndication" and effect is not None:
        x, by_rule = ratio_strength(effect["value"], half)
        if abs(by_rule - s) < 5e-7:
            return "outcome ratio", (f"the outcome-ratio rule. The {effect['measure']} is {effect['value']:g}, so "
                                     f"x = |ln {effect['value']:g}| = {num(x)} and s = x / (x + h) = "
                                     f"{num(x)} / ({num(x)} + {num(half)}) = {num(s)}.")
    floors = {"ChEMBLIndication": "No outcome trial with a usable ratio is recorded for this pair, so the link says "
                                  "\"approved, protective, size unknown\".",
              "PubMedRandomizedControlledTrial": "The builder does not turn the size of a biomarker change into a "
                                                 "strength; the change itself stays in the source note.",
              "PubMedMendelianRandomization": "A Mendelian randomisation estimate is per unit of lifelong exposure, which "
                                              "the builder does not put on the scale of a drug's effect. The link carries "
                                              "the direction only."}
    if s == 0.5 and kind in floors:
        return "floor", f"{num(s)}, the floor. {floors[kind]}"
    fixed = {"ChEMBLMechanism": "the builder's fixed constant for a direct drug-to-target interaction recorded in ChEMBL.",
             "UniProtFunction": "the builder's fixed constant for a gene's stated role in a pathway."}
    if kind in fixed:
        return "fixed constant", f"{num(s)}, {fixed[kind]}"
    raise PageError(f"no strength rule explains the link {link['key']} ({kind}, strength {s})")


def _links(record: dict, routes: list) -> list[dict]:
    """The page's links in the order it names them: those on counted routes, then those of the mechanism walk."""
    out: list[dict] = []
    seen: set = set()
    for route in routes:
        for e in route["evidence"]:
            key = f"{e['from']}>{e['to']}"
            if key in seen:
                continue
            seen.add(key)
            stored = record["links"][key]
            src = source_of(stored)
            if src is None or src["tier"] != e["tier"]:
                raise PageError(f"{key}: the stored source atom and the ranker's evidence entry disagree on the tier")
            out.append({"key": key, "from": e["from"], "to": e["to"], "sign": e["sign"], "strength": e["strength"],
                        "confidence": e["confidence"], "kind": src["kind"], "tier": src["tier"], "stored": stored,
                        "ids": study_ids(stored), "on_route": True})
    for stored in record["mechanism_walk"]["links"]:
        key = f"{stored['from']}>{stored['to']}"
        src = source_of(stored)
        if src is None:
            raise PageError(f"{key}: no source atom")
        out.append({"key": key, "from": stored["from"], "to": stored["to"], "sign": stored["sign"],
                    "strength": stored["strength"], "confidence": stored["confidence"], "kind": src["kind"],
                    "tier": src["tier"], "stored": stored, "ids": study_ids(stored), "on_route": False})
    for i, link in enumerate(out, start=1):
        link["label"] = f"L{i}"
    return out


def _shared_unit(links: list[dict], routes: list) -> tuple[int, list[dict]]:
    """The evidence unit every counted route carries, and the links whose study ids make it one unit."""
    common = set(routes[0]["units"])
    for r in routes[1:]:
        common &= set(r["units"])
    if len(common) != 1:
        raise PageError("the page says all routes share one evidence unit; the recorded routes do not")
    group = [l for l in links if l["on_route"] and l["ids"]]
    # links joined by a shared study id, starting from the first
    members = [group[0]]
    ids = set(group[0]["ids"])
    grew = True
    while grew:
        grew = False
        for l in group:
            if l not in members and ids & set(l["ids"]):
                members.append(l)
                ids |= set(l["ids"])
                grew = True
    keys = {m["key"] for m in members}
    for r in routes:
        if not any(f"{e['from']}>{e['to']}" in keys for e in r["evidence"]):
            raise PageError("a counted route holds none of the links that form the shared evidence unit")
    return next(iter(common)), sorted(members, key=lambda l: l["label"])


def rosuvastatin_page(inputs: Any, answers: dict, spike: dict) -> str:
    record = inputs.records["rosuvastatin"]
    spec = CASES["rosuvastatin"]
    compound = record["compound"]
    item, constants, pool = record["item"], record["constants"], record["pool"]
    targets = record["response"]["disease_targets"]
    routes = sorted(item["routes"], key=lambda r: (r["hops"], targets.index(r["nodes"][-1])))
    for i, r in enumerate(routes, start=1):
        r["label"] = f"R{i}"
    links = _links(record, routes)
    labels = {l["key"]: l["label"] for l in links}
    by_key = {l["key"]: l for l in links}
    tiers = constants["tiers"]
    half = constants["outcome_ratio_half_saturation"]
    pols = policies(constants)
    trace = item["trace"]
    side = item["protective"]
    best = next(r for r in routes if r["nodes"] == side["best_route"]["nodes"])
    if side["read_out"] != "best_route" or item.get("harmful") or len(best["evidence"]) != 1:
        raise PageError("the page describes a protective side read from one direct link and no harmful side")
    trial = by_key[f"{best['nodes'][0]}>{best['nodes'][1]}"]
    ldl_routes = [r for r in routes if r["kind"] == "biomarker"]
    figure_route = next(r for r in ldl_routes if r["nodes"][-1] == "CoronaryHeartDisease")
    versions = chainer_versions(answers)
    papers = inputs.records["rapamycin"]["fold"]["papers"]

    def route_links(r: dict) -> str:
        return " then ".join(labels[f"{e['from']}>{e['to']}"] for e in r["evidence"])

    def path(r: dict) -> str:
        return " → ".join(code(n) for n in r["nodes"])

    out: list[str] = ["<!-- GENERATED by scripts/atlas/examples/build.py from docs/pln_examples/recorded/. Do not edit by hand. -->",
                      "", "# Rosuvastatin and cardiovascular disease: one case, every number", ""]
    out += [
        "This page follows one question through our ranker, from the stored links to the final score, and then puts the "
        "same facts through PeTTaChainer. It is written for readers who know PLN and know neither our code nor the "
        "biology. Every figure is produced by code from a recorded run of the ranker, from our study records and from the "
        "chainer's saved answers; none was typed by hand (the last section says how).", "",
        "Three terms are used throughout:", "",
        "- A **link** is our unit of knowledge: `(Effect A B Sign (stv s c))`, read \"A moves B\". `Pos` means more A gives "
        "more B; `Neg` means more A gives less B. `s` is the strength and `c` the confidence. Our strength is a graded "
        "\"how much\" between 0 and 1. It is not a probability of B given A (section 2 says how it is set).",
        "- A **route** is a chain of links from the compound to the disease. Its sign is the product of the link signs, so "
        "a `Neg` route to a disease is protective.",
        "- The **score** of a compound is its protective side minus its harmful side. Each side is the strength times the "
        "confidence of that side's conclusion.", ""]

    # ── 1 ──
    out += ["## 1. The question and today's answer", "",
            f"**Question.** How strongly does our evidence say that taking rosuvastatin, a cholesterol-lowering drug of the "
            f"statin class, lowers cardiovascular disease?", "",
            f"The request names the disease and a risk profile ({code(record['request']['pc_groups'][0])}, "
            f"{record['request']['risk_window']} window: one row of our risk model for men). The profile matters here in one "
            f"way: its row lists high cholesterol, and that is what allows a route through LDL cholesterol.", ""]
    out += table("1.1", "The ranker's answer today.", ["Item", "Value"], [
        ["Score", num(item["score"])],
        ["Rank", f"{item['rank']} of {count(pool['size'])} scored candidates"],
        ["Protective side", f"{tv(side['strength'], side['confidence'])}, read from one route: {trial['label']}, the trial link"],
        ["Harmful side", "none"],
        ["Routes found", f"{len(routes)}; none is revised with another (section 3)"]])
    second, third = pool["top"][1], pool["top"][2]
    out += [f"The next two candidates score {num(second['score'])} ({second['name']}) and {num(third['score'])} "
            f"({third['name']}).", ""]
    unit, members = _shared_unit(links, routes)
    other = inputs.records["rapamycin"]
    chain = ((other["item"].get("animal_lifespan") or {}).get("routes") or [{}])[0]
    if [r["label"] for r in routes if r["combined"]] != [best["label"]] or "mechanistic" in pool["route_kinds"] \
            or set(pool["route_kinds"]) != {"direct", "biomarker"} or other["item"]["routes"] \
            or chain.get("hops", 0) < 2 or len(other["fold"]["items"][0]["members"]) != papers:
        raise PageError("the paragraph on what the case shows no longer matches the recorded runs")
    out += [f"**What this case shows.** The answer rests on one stored link, {trial['label']}. All {len(routes)} routes "
            f"include a link that rests on the same study, so they share one evidence unit and nothing is revised: the "
            f"chains of section 3 are computed and then set aside in favour of the best route. No candidate in this request has a route through a "
            f"mechanism (the {count(pool['size'])} candidates' routes to the disease are "
            f"{count(pool['route_kinds']['direct'])} direct links and {count(pool['route_kinds']['biomarker'])} routes "
            f"through a biomarker). For a case where a chain and a real revision, of {papers} papers, decide the score, see "
            f"the [rapamycin page](rapamycin.md).", ""]

    # ── 2 ──
    out += ["## 2. The starting links", "",
            f"{len(links)} stored links matter here. {sum(1 for l in links if l['on_route'])} of them lie on routes that reach "
            f"the disease ({links[0]['label']} to {[l for l in links if l['on_route']][-1]['label']}). The other "
            f"{sum(1 for l in links if not l['on_route'])} start a mechanism route that stops before it reaches the disease "
            f"(section 3 says why). All {len(links)} were written by what this page calls *the builder*: the scripts that "
            f"build the knowledge-base files from ChEMBL, PubMed and the other sources.", "",
            "Truth values are assigned by three conventions:", "",
            f"- **Confidence is a tier constant.** Every link is filed under one of {len(tiers)} evidence categories, which we call "
            "*tiers* (\"single human trial\", \"Mendelian randomisation\" and so on). Each tier has one confidence, set by "
            "hand in `epistemic_calibration.metta`. A link's confidence is its tier's constant. It does not depend on the "
            "size of the study.",
            f"- **Strength follows one of three rules.** Where a trial's primary end point gives an outcome ratio (a hazard "
            f"ratio, say), s = x / (x + h) with x = |ln ratio| and h = {num(half['value'])}. h is the median of x over the "
            f"approved drugs that have such a ratio, so a drug with the median effect gets 0.50 "
            f"({code(half['file'])}). Where there is no usable ratio, s = 0.50, which we call the *floor*: the direction is "
            f"known, the size is not. Mechanism links take a fixed constant per kind of link.",
            "- **An evidence unit is a study.** A link names the study it rests on in `EvidenceId` atoms. Links whose study "
            "ids overlap are one *evidence unit*, and routes that share a unit are treated as one piece of evidence.", ""]
    rows = []
    rules: dict[str, tuple[str, str]] = {}
    for l in links:
        effect = None
        for sid in l["ids"]:
            pmid = pmid_of(sid)
            if pmid and pmid in inputs.studies:
                kb = study_link(inputs.study(pmid), l["from"], l["to"]).get("kb_effect")
                effect = effect or kb
        rules[l["key"]] = _explain(l, effect, constants)
        if abs(tiers[l["tier"]]["value"] - l["confidence"]) > 1e-12:
            raise PageError(f"{l['key']}: the confidence is not its tier's constant")
        rows.append([l["label"], f"{code(l['from'])} → {code(l['to'])}", code(l["sign"]), tv(l["strength"], l["confidence"]),
                     rules[l["key"]][0], f"{code(l['tier'])} {num(l['confidence'])}",
                     ", ".join(code(i) for i in l["ids"]) or "none"])
    out += table("2.1", "The links, as stored.", ["Link", "From → to", "Sign", "(s, c)", "Strength rule", "Tier and its constant",
                                                  "Study ids"], rows)
    used = sorted({l["tier"] for l in links}, key=lambda t: -tiers[t]["value"])
    out += table("2.2", f"The tiers these links use ({len(used)} of the {len(tiers)}).",
                 ["Tier", "Confidence", "Set in", "Links"],
                 [[code(t), num(tiers[t]["value"]), code(tiers[t]["file"]),
                   ", ".join(l["label"] for l in links if l["tier"] == t)] for t in used])

    explained: dict[str, str] = {}
    derived: dict[tuple, str] = {}
    for l in links:
        out += [f"**{l['label']}: {NICKNAMES[l['key']]}.**", ""]
        out += atoms_block(link_atoms(l["stored"]))
        shown = False
        for sid in l["ids"]:
            pmid = pmid_of(sid)
            if pmid and pmid in inputs.studies:
                out += study_lines(pmid, inputs.study(pmid), l["from"], l["to"])
                shown = True
        if not shown:
            out += ["- *Study record*: none. The link cites a database entry, not a paper."]
        rule = (l["kind"], rules[l["key"]][0])
        if rule in derived and rules[l["key"]][0] == "floor":
            out += [f"- *Strength*: {num(l['strength'])}, the floor, for the same reason as {derived[rule]}."]
        else:
            derived.setdefault(rule, l["label"])
            out += [f"- *Strength*: {rules[l['key']][1]}"]
        if l["kind"] in explained:
            out += [f"- *Confidence*: {num(l['confidence'])}, tier {code(l['tier'])}, for the same reason as {explained[l['kind']]}."]
        else:
            explained[l["kind"]] = l["label"]
            out += [f"- *Confidence*: {num(l['confidence'])}, the constant of the tier {code(l['tier'])}. {CONFIDENCE_WHY[l['kind']]}"]
        out += [""]

    # ── 3 ──
    leak = constants["leak"]
    scale = 1.0 - leak
    out += ["## 3. Every rule application, route by route", "",
            "The engine is patham9's PLN library running on PeTTa. The library has no rule for a signed, graded link, so "
            "our code encodes each link and then calls the library's rules:", "",
            "1. A node X becomes the statement `(State X)`.",
            f"2. A link from A to B with truth value (s, c) becomes `(Implication (State A) (State B))` with truth value "
            f"({num(leak)} + {num(scale)}·s, c). For a `Neg` link the consequent is `(Not (State B))`.",
            "3. The chain is run twice: with `(State compound)` at (1, 1), \"taken\", and at (0, 1), \"not taken\".",
            f"4. Two library rules do the work. **Modus Ponens**: from a premise (f1, c1) and an implication (f2, c2), "
            f"conclude (f1·f2 + {num(leak)}·(1 − f1), c1·c2). **Negation elimination**: from `(Not B)` at (f, c), conclude "
            f"`B` at (1 − f, c).",
            f"5. The read-out is ours, not a PLN rule: route strength = |taken − not taken| / {num(scale)}^links, and route "
            f"confidence = the library's confidence × {num(constants['hop_discount'])}^(links − 1).", "",
            f"The net effect is simple. A route's strength is the product of its link strengths, because the "
            f"{num(leak)} and the {num(scale)} cancel exactly. Its confidence is the product of its link confidences, times "
            f"{num(constants['hop_discount'])} for every link after the first. That {num(constants['hop_discount'])} is our "
            f"own constant.", ""]
    readouts = []
    for n, r in enumerate(routes, start=1):
        conclusion = conclusion_of(trace, r["nodes"])
        if abs(conclusion["strength"] - r["strength"]) > 1e-12 or abs(conclusion["confidence"] - r["confidence"]) > 1e-12:
            raise PageError(f"{r['label']}: the trace and the route disagree")
        out += table(f"3.{n}", f"Route {r['label']}: {path(r)} (links {route_links(r)}).", RULE_HEADER,
                     rule_rows(conclusion, labels))
        readouts.append(readout_row(r["label"], conclusion))
    n_tables = len(routes)
    out += table(f"3.{n_tables + 1}", "The read-out of each route.", READOUT_HEADER, readouts)
    check = trace["check"]
    if check["mismatched"] or check["reproduced"] != check["applications"]:
        raise PageError("the recorded trace has rule applications the ranker could not reproduce")
    out += [f"The recorded trace holds {check['applications']} rule applications for this case. The ranker recomputed each "
            f"from the library's formula and all {check['reproduced']} agree.", ""]

    subtypes = [c for c in record["context"] if c["text"].startswith("(Inheritance ")]
    out += ["### How the routes combine", "",
            "Two routes may be revised (merged as independent evidence) only if they share no evidence unit. Otherwise the "
            "better one stands alone.", ""]
    out += table(f"3.{n_tables + 2}", "The routes and their evidence units.",
                 ["Route", "Links", "(s, c)", "s × c", "Evidence units", "What the ranker does"],
                 [[r["label"], route_links(r), tv(r["strength"], r["confidence"]), num(r["strength"] * r["confidence"]),
                   ", ".join(str(u) for u in sorted(r["units"])),
                   "kept: the best route of its unit" if r is best else f"shares unit {unit} with {best['label']}: not counted again"]
                  for r in routes])
    out += [f"Unit {unit} is formed by {', '.join(m['label'] for m in members[:-1])} and {members[-1]['label']}: their study "
            f"ids overlap ({', '.join(code(i) for i in sorted({i for m in members for i in m['ids']}))}), so the "
            f"trial and the approval record count as one study. Every route contains one of these links, so all "
            f"{len(routes)} routes are one piece of evidence. The ranker keeps the best of them, {best['label']}, and revises "
            f"nothing. The protective side is therefore {tv(side['strength'], side['confidence'])} and the score is "
            f"{num(side['strength'])} × {num(side['confidence'])} = {num(item['score'])}.", ""]
    if subtypes:
        out += ["Routes that end at coronary heart disease or heart attack count for the request because the knowledge base "
                f"declares them subtypes of cardiovascular disease ({', '.join(code(c['text']) for c in subtypes)}). No "
                "truth value is attached to that step.", ""]

    # what revision would give
    whatif = []
    lower = True
    for p in pols:
        a, b = p.route(links_of(best)), p.route(links_of(figure_route))
        merged = p.combine([a, b])
        lower = lower and merged.value < a.value
        whatif.append([policy_name(p), valuation_cell(a), valuation_cell(b), valuation_cell(merged), num(merged.value),
                       num(a.value)])
    out += [f"What would revision do if the LDL route were independent of the trial, for instance if "
            f"{labels[figure_route['evidence'][0]['from'] + '>' + figure_route['evidence'][0]['to']]} came from a different "
            f"study? Table 3.{n_tables + 3} shows it under each rule set of section 4. It is a what-if, not what the ranker "
            f"did.", ""]
    out += table(f"3.{n_tables + 3}", f"What-if: {best['label']} revised with {figure_route['label']} as if they were "
                 f"independent.", ["Rule set", best["label"], figure_route["label"], "Revised", "Revised s × c",
                                   f"{best['label']} alone, s × c"], whatif)
    if lower:
        out += ["In every row revision lowers s × c, because revision averages the two strengths. The ranker's read-out "
                "takes the larger of the best route and the revision, so the trial link would stand either way.", ""]

    walk = record["mechanism_walk"]
    refused = walk["refused"]
    if not refused or pool["route_kinds"].get("mechanistic"):
        raise PageError("the page says the mechanism route is refused and that no candidate has one")
    mech = [l for l in links if not l["on_route"]]
    out += ["### The mechanism route that stops", "",
            f"{mech[0]['label']} and {mech[-1]['label']} lead from the drug to its target enzyme and on to "
            f"{code(walk['ends'][0])}. A mechanism route needs one more link, from the pathway to an ageing mechanism, and "
            f"the knowledge base declines to state it: \"{refused[0]['reason_short']}\". So rosuvastatin has no mechanism "
            f"route. In this request no candidate has one: the {count(pool['size'])} candidates have "
            f"{count(pool['route_kinds'].get('direct', 0))} direct routes and {count(pool['route_kinds'].get('biomarker', 0))} "
            f"routes through a biomarker. Section 4 still values the two links, to show what each rule set would make of "
            f"them.", ""]

    # ── 4 ──
    out += ["## 4. The conclusion under each rule set", "",
            "We can value a route in five ways. The first is what the ranker uses today.", "",
            f"- `legacy`: strength = product of the link strengths; confidence = product of the link confidences × "
            f"{num(constants['hop_discount'])} per link after the first. Section 3 in one line.",
            f"- `libpln`: the library's Modus Ponens applied link by link to the strengths as stored, "
            f"s = f1·f2 + {num(leak)}·(1 − f1), c = c1·c2, without our encoding and read-out.",
            "- `uptake_v1`: the deduction policy of Khellar Crawford's \"Confidence at Uptake\" draft. s = a·r + (1 − a)·q0, "
            "where q0 is the rate of the conclusion when the premise does not hold. Our links do not state q0, so the "
            "strength is a range; c = product of the confidences.",
            "- `beta_variance`: a Python port of Roman Treutlein's formulas in PeTTaChainer. A confidence c stands for a "
            "count n = c·k / (1 − c); a truth value is a Beta distribution with variance s(1 − s) / (n + 1); Modus Ponens "
            "propagates the variance and converts it back to a confidence. A rule's \"without\" side, P(B | not A), is "
            "unknown for our links and enters as (0.5, 0), a uniform prior. Shown at k = 800, the chainer's default, and at "
            "k = 1.", ""]
    value_rows = []
    for r in routes:
        cells = [p.route(links_of(r)) for p in pols]
        if abs(cells[0].strength - r["strength"]) > 1e-12 or abs(cells[0].confidence - r["confidence"]) > 1e-12:
            raise PageError(f"{r['label']}: `legacy` does not reproduce the ranker's own value")
        value_rows.append([f"{r['label']} ({route_links(r)})"] + [valuation_cell(v) for v in cells])
    mech_links = [(l["strength"], l["confidence"]) for l in mech]
    value_rows.append([f"{' then '.join(l['label'] for l in mech)} (no route)"] + [valuation_cell(p.route(mech_links)) for p in pols])
    out += table("4.1", "Each route under each rule set: (strength, confidence), or a strength range and a confidence.",
                 ["Route"] + [policy_name(p) for p in pols], value_rows)
    out += [f"A route of one link ({', '.join(r['label'] for r in routes if r['hops'] == 1)}) comes back unchanged under "
            f"every rule set, because the premise is certain. The rule sets differ only on chains.", ""]
    step_rows = []
    for p in pols:
        if p.name != "beta_variance":
            continue
        for step in p.route(links_of(figure_route)).steps:
            link = figure_route["evidence"][step["hop"] - 1]
            v = step["variances"]
            step_rows.append([f"{p.k:g}", labels[f"{link['from']}>{link['to']}"], tv(*step["antecedent"]), tv(*step["link"]),
                              tv(*step["without"]), f"{num(v['with'], 6)}, {num(v['without'], 6)}, {num(v['antecedent'], 6)}",
                              num(step["variance"], 6), tv(step["strength"], step["confidence"]),
                              count(round(tvp.confidence_to_count(step["confidence"], p.k), 2))])
    out += table("4.2", f"`beta_variance` on {figure_route['label']}, link by link.",
                 ["k", "Link", "Antecedent", "\"With\" side (the link)", "\"Without\" side", "Variances: with, without, antecedent",
                  "Variance of the result", "Result (s, c)", "Count the result's confidence stands for"], step_rows)
    out += ["The strength does not fall along the chain because the unknown \"without\" side is centred on 0.5: whatever "
            "the first link leaves undecided is filled with one half. The uniform prior's variance (1/12) dominates the "
            "result, so at either k the conclusion stands for only a handful of observations. k then decides what a "
            "handful is worth.", ""]
    rank_rows = []
    for p in record["policy_ranks"]:
        rank_rows.append([policy_name(p["policy"]), num(p["score"]), p["rank"], p["first"], num(p["kendall_tau"])])
    out += table("4.3", f"Rosuvastatin in the whole list of {count(pool['size'])} candidates under each rule set.",
                 ["Rule set", "Score", "Rank", "First in the list", "Kendall tau against today's order"], rank_rows)
    moved = [p for p in record["policy_ranks"] if p["rank"] != item["rank"]]
    if any(abs(p["score"] - item["score"]) > 1e-12 for p in record["policy_ranks"]):
        raise PageError("the page says rosuvastatin's own score is the same under every rule set")
    text = "Rosuvastatin's own score never changes, because it rests on a single link."
    for p in moved:
        if not all("drugage" in a["evidence_kinds"] for a in p["above"]):
            raise PageError("the page says every candidate that overtakes rosuvastatin holds animal-lifespan evidence")
        text += (f" Under {policy_name(p['policy'])} it falls to rank {p['rank']}: the {len(p['above'])} candidates that "
                 f"overtake it all hold animal-lifespan evidence, whose three-link route this rule set values far above "
                 f"what `legacy` gives it (the rapamycin page shows that route).")
    out += [text, ""]

    # ── 5 ──
    out += ["## 5. The same case in PeTTaChainer", "",
            f"PeTTaChainer is Roman Treutlein's chainer. We wrote this page's facts in its language and ran them in an "
            f"installed copy (PeTTaChainer commit `{versions['PeTTaChainer'][:7]}`, PeTTa `{versions['PeTTa'][:7]}`) at "
            f"k = {K_VALUES[0]}, its default, and at k = {K_VALUES[1]}. The case file is "
            f"[`chainer/cases/rosuvastatin.metta`](chainer/cases/rosuvastatin.metta); the answers are in "
            f"[`chainer/output/`](chainer/output/).", "",
            "How we wrote a link as a rule. These are our assumptions, and corrections are welcome:", "",
            "- Taking the drug is the statement `(TakesRosuvastatin)`, stored as certain, `(STV 1.0 1.0)`.",
            "- The chainer has no sign, so a node becomes a statement that names its direction: `(LDLCholesterolLowered)`.",
            "- A link (s, c) becomes `(Implication <from> <to>)` with `(STV s c)`. The chainer reads s as P(to | from), "
            "which our strength is not, and the rule says nothing about P(to | not from).",
            "- A route that ends at a subtype of the disease is written as ending at the disease, which is how our ranker "
            "counts it.", ""]
    disease = chainer.statement(record["response"]["disease_symbol"], "Neg")
    ldl = chainer.statement(figure_route["nodes"][1], "Neg")
    pathway = chainer.statement(walk["ends"][0], "Neg")
    ours_best = tv(side["strength"], side["confidence"])
    c_rows = [
        ["`rosuTrial`", f"{trial['label']} alone", code(disease), tv(best["strength"], best["confidence"])],
        ["`rosuLdl`", f"{figure_route['label']}, first link", code(ldl),
         tv(figure_route["evidence"][0]["strength"], figure_route["evidence"][0]["confidence"])],
        ["`rosuLdl`", f"{figure_route['label']}, whole route", code(disease), tv(figure_route["strength"], figure_route["confidence"])],
        ["`rosuHmgcr`", f"{' then '.join(l['label'] for l in mech)}", code(pathway), "not chained: no route"],
        ["`rosuTrialAndRoute`", f"{trial['label']} and {figure_route['label']}", code(disease), f"{ours_best}: {best['label']} stands"],
        ["`rosuTrialAndApproval`", f"{links[0]['label']} and {links[1]['label']}", code(disease), f"{ours_best}: one unit, {best['label']} stands"],
        ["`rosuAll`", "all four routes", code(disease), f"{ours_best}: one unit, {best['label']} stands"],
    ]
    for row in c_rows:
        row += chainer_cells(answers, row[0].strip("`"), row[2].strip("`"), chainer)
    out += table("5.1", "PeTTaChainer's answers beside our ranker's.",
                 ["Case", "Facts given", "Statement asked", "Our ranker today", f"Chainer, k = {K_VALUES[0]}",
                  f"Chainer, k = {K_VALUES[1]}", "How the chainer derived it"], c_rows)
    # the port against the chainer, on the plain chains
    for case, label, chain in (("rosuLdl", disease, links_of(figure_route)), ("rosuHmgcr", pathway, mech_links),
                               ("rosuTrial", disease, links_of(best))):
        for k in K_VALUES:
            got = chainer.one(answers, k, case, label)
            want = tvp.value_route(chain, "beta_variance", k=float(k))
            if abs(got["strength"] - want.strength) > 1e-9 or abs(got["confidence"] - want.confidence) > 1e-9:
                raise PageError(f"{case} at k = {k}: the chainer and the beta_variance port disagree")
    out += ["On plain chains the chainer returns exactly the `beta_variance` column of Table 4.1, so our Python port of "
            "its formulas is faithful.", ""]
    check_c = [chainer.one(spike, k, "checkC", "ChdRiskLowered") for k in K_VALUES]
    check_d = [chainer.one(spike, k, "checkD", "ChdRiskLowered") for k in K_VALUES]
    case_1 = [chainer.one(spike, k, "case1", "ChdRiskLowered") for k in K_VALUES]
    for k, a in zip(K_VALUES, case_1):
        b = chainer.one(answers, k, "rosuLdl", disease)
        if abs(a["strength"] - b["strength"]) > 1e-12 or abs(a["confidence"] - b["confidence"]) > 1e-12:
            raise PageError("the spike's case 1 and this page's rosuLdl are the same route and should agree")
    out += table("5.2", f"Two checks from our earlier spike on the same LDL route ({figure_route['label']}), from its "
                 f"committed output (`docs/pettachainer_spike/output/`).",
                 ["Check", "What was changed", f"Chainer, k = {K_VALUES[0]}", f"Chainer, k = {K_VALUES[1]}"],
                 [["`checkC`", "both conclusions declared complete: only these rules can make them true",
                   *[tv(r["strength"], r["confidence"]) for r in check_c]],
                  ["`checkD`", "four more people stored, none taking the drug, one with both conclusions true (a made-up population)",
                   *[tv(r["strength"], r["confidence"]) for r in check_d]]])
    r800 = {name: chainer.one(answers, K_VALUES[0], name, disease) for name in ("rosuLdl", "rosuTrialAndRoute", "rosuTrialAndApproval", "rosuAll")}
    r1 = {name: chainer.one(answers, K_VALUES[1], name, disease) for name in r800}
    # the reading of rosuAll's proof term that difference 5 states, checked before it is written
    twice = []
    for k, got in zip(K_VALUES, (r800, r1)):
        proof = read_atom(got["rosuAll"]["proof"])
        pair, middle = got["rosuTrialAndApproval"], chainer.one(answers, k, "rosuLdl", chainer.statement(ldl_routes[0]["nodes"][1], "Neg"))
        if proof[0] != "conditioned" or proof[2][0] != "specializes" or proof[2][1] != proof[3] \
                or proof[3] != read_atom(pair["proof"]) or proof[3][0] != "merge/revision":
            raise PageError("rosuAll's proof term is not the same revised pair in both branches of a condition")
        mixed = tvp.beta_modus_ponens((middle["strength"], middle["confidence"]), (pair["strength"], pair["confidence"]),
                                      (pair["strength"], pair["confidence"]), float(k))
        if abs(mixed[1] - got["rosuAll"]["confidence"]) > 1e-6:
            raise PageError("rosuAll's confidence is not the mix of two independent copies of the revised pair")
        before = tvp.confidence_to_count(pair["confidence"], float(k))
        after = tvp.confidence_to_count(got["rosuAll"]["confidence"], float(k))
        twice.append([count(round(n) if n >= 100 else round(n, 2)) for n in (before, after)])
    if not (r800["rosuTrialAndRoute"]["how"] == "specializes" and r800["rosuTrialAndApproval"]["how"] == "merge/revision"
            and abs(r800["rosuTrialAndApproval"]["confidence"] - r1["rosuTrialAndApproval"]["confidence"]) < 1e-9):
        raise PageError("the chainer's proofs are not the ones the page describes")
    out += ["Where the chainer behaves differently from our ranker:", "",
            f"1. **A route's strength.** For {figure_route['label']} the chainer gives strength "
            f"{num(r800['rosuLdl']['strength'])} where we give {num(figure_route['strength'])}. It fills the unknown "
            f"\"without\" side with 0.5; our product is what it returns only when the conclusions are declared complete "
            f"(`checkC`: strength {num(check_c[0]['strength'])}).",
            f"2. **A route's confidence.** {num(r800['rosuLdl']['confidence'])} at k = {K_VALUES[0]} and "
            f"{num(r1['rosuLdl']['confidence'])} at k = {K_VALUES[1]}, against our {num(figure_route['confidence'])}. Ours "
            f"sits between the two and has no k.",
            f"3. **A direct rule wins over a route.** Given {trial['label']} and {figure_route['label']} to the same "
            f"conclusion, the chainer keeps the direct rule and drops the route (`specializes`): "
            f"{tv(r800['rosuTrialAndRoute']['strength'], r800['rosuTrialAndRoute']['confidence'])}. It does this whatever "
            f"studies the two rest on. Our ranker reaches the same number here for a different reason, the shared evidence "
            f"unit; had the route been independent we would have revised the two (Table 3.{n_tables + 3}).",
            f"4. **Two direct rules are always revised.** Given {links[0]['label']} and {links[1]['label']} the chainer "
            f"revises them into {tv(r800['rosuTrialAndApproval']['strength'], r800['rosuTrialAndApproval']['confidence'])}, "
            f"the same at both k. We count the approval and its trial as one unit and keep "
            f"{ours_best}. The chainer has no notion of two rules sharing a study unless we merge them before it sees them.",
            f"5. **Everything together.** With all four routes the chainer conditions on the middle statement and returns "
            f"{tv(r800['rosuAll']['strength'], r800['rosuAll']['confidence'])} at k = {K_VALUES[0]} and "
            f"{tv(r1['rosuAll']['strength'], r1['rosuAll']['confidence'])} at k = {K_VALUES[1]}: a lower strength and a "
            f"higher confidence than our {ours_best}. Its proof term shows where the confidence comes from: the same "
            f"revised pair of direct rules ({links[0]['label']} with {links[1]['label']}, case `rosuTrialAndApproval`) is "
            f"the conclusion of both branches of the condition, and the branches are mixed as two independent estimates. "
            f"That raises the pair's confidence from {num(r800['rosuTrialAndApproval']['confidence'])} to "
            f"{num(r800['rosuAll']['confidence'])} at k = {K_VALUES[0]} (as counts, about {twice[0][0]} to about "
            f"{twice[0][1]}) and to {num(r1['rosuAll']['confidence'])} at k = {K_VALUES[1]} (about {twice[1][0]} to about "
            f"{twice[1][1]}), with no new evidence about those rules.",
            f"6. **Base rates.** Once other individuals are stored, the chainer's answer moves with their rates "
            f"(`checkD`: strength {num(check_d[0]['strength'])} at k = {K_VALUES[0]}, {num(check_d[1]['strength'])} at "
            f"k = {K_VALUES[1]}). Our ranker has no population and no base rates.", "",
            f"Where they agree: a single link from a certain premise comes back unchanged, and revision is the same "
            f"formula (the rapamycin page checks it on {papers} papers).", ""]

    # ── 6 ──
    out += ["## 6. What study size would do", "",
            "The chainer's reading of confidence is a count: c = n / (n + k). Our tier constants are not counts. Table 6.1 "
            "puts the two side by side, taking one participant as one observation, which is itself an assumption "
            "(question 1 below).", ""]
    size_rows = []
    for l in links:
        for sid in l["ids"]:
            pmid = pmid_of(sid)
            if not (pmid and pmid in inputs.studies):
                continue
            study = inputs.study(pmid)
            people = (study["read"].get("participants") or {}).get("value")
            size_rows.append([l["label"], study_name(pmid, study), count(people) if people else "not stated in the abstract",
                              num(l["confidence"]),
                              *([num(tvp.count_to_confidence(people, float(k)), 6) for k in K_VALUES] if people else ["", ""])])
    out += table("6.1", "The confidence a study's size would give, beside the stored tier constant.",
                 ["Link", "Study", "Participants", "Stored confidence (tier)"] + [f"n / (n + k), k = {k}" for k in K_VALUES],
                 size_rows)
    out += table("6.2", "The stored tier constants read as counts, n = c·k / (1 − c).",
                 ["Tier", "Confidence"] + [f"Count at k = {k}" for k in K_VALUES],
                 [[code(t), num(tiers[t]["value"]), *[count(round(tvp.confidence_to_count(tiers[t]["value"], float(k)), 2))
                                                      for k in K_VALUES]] for t in used])
    top = tiers[trial["tier"]]["value"]
    out += [f"So our {num(top)} stands for about {count(round(tvp.confidence_to_count(top, float(K_VALUES[0]))))} "
            f"observations at k = {K_VALUES[0]} and about {count(round(tvp.confidence_to_count(top, float(K_VALUES[1])), 2))} at "
            f"k = {K_VALUES[1]}, while the trial behind {trial['label']} randomised many more. Under either k a count-based "
            f"confidence would put every large human study close to 1, and the tiers' ordering by design would disappear "
            f"unless design enters some other way (question 4).", ""]

    two = inputs.two_arm(spec["count_illustration"])
    events_only = inputs.study(spec["events_only"])
    jupiter = inputs.study(pmid_of(next(i for i in trial["ids"] if pmid_of(i))))
    jupiter_primary = next(o for o in jupiter["read"]["outcomes"] if o.get("role") == "primary")
    not_served = {n["pmid"]: n for n in inputs.quotes["not_served"]}
    if any("events" in p for p in jupiter_primary.get("per_arm", ())) or jupiter["pmid"] not in not_served \
            or events_only["pmid"] not in not_served or any("n" in a for a in events_only["read"]["arms"]):
        raise PageError("the page says JUPITER's abstract has rates only and ASCOT-LLA's has events without group sizes")
    eo_primary = next(o for o in events_only["read"]["outcomes"] if o.get("role") == "primary")
    out += ["**A link as a two-sided rule with counts.** The chainer can take a trial as one rule with both sides stated: "
            "P(event | drug) and P(event | no drug), each with the confidence its group size gives. That needs both "
            "groups' events and sizes.", "",
            f"- {study_name(jupiter['pmid'], jupiter)}, the trial behind {trial['label']}: the abstract gives rates per 100 "
            f"person-years and the hazard ratio, and no events or group sizes. PubMed lists no PubMed Central copy of the "
            f"paper, so its full text could not be read for this page. The counts are therefore not shown here. (The "
            f"spike's case 3 used per-group counts for this trial that have not been verified against the paper, so they "
            f"are not repeated here.)",
            f"- {study_name(events_only['pmid'], events_only)}, an atorvastatin trial: the abstract gives the events, "
            f"{' and '.join(count(p['events']) for p in eo_primary['per_arm'])}, among "
            f"{count(events_only['read']['participants']['value'])} people randomised, and not the size of each group. No "
            f"PubMed Central copy either.",
            f"- {study_name(two['pmid'], two['record'])}, a trial of {two['compound'].lower()}, another LDL-lowering drug "
            f"(according to PubMed, {doi_link(two['record'])}): the abstract states both, so it serves as the "
            f"illustration.", ""]
    out += [f"The abstract's sentence: \"{sentence(two['outcome']['quote'])}\"", ""]
    side_rows = []
    for name, key in (("with (" + two["compound"].lower() + ")", "with"), ("without (placebo)", "without")):
        s = two[key]
        side_rows.append([name, f"{count(s['events'])} / {count(s['n'])}", num(s["events"] / s["n"]),
                          *[num(tvp.count_to_confidence(s["n"], float(k)), 6) for k in K_VALUES]])
    out += table("6.3", f"{two['study']} as a two-sided rule.",
                 ["Side", "Events / group size", "Strength"] + [f"Confidence, k = {k}" for k in K_VALUES], side_rows)
    taken = [chainer.one(answers, k, "twoArm", "PrimaryEvent") for k in K_VALUES]
    control = [chainer.one(answers, k, "twoArmControl", "PrimaryEvent") for k in K_VALUES]
    for k, a, b in zip(K_VALUES, taken, control):
        for got, s in ((a, two["with"]), (b, two["without"])):
            if abs(got["strength"] - s["events"] / s["n"]) > 1e-12 \
                    or abs(got["confidence"] - tvp.count_to_confidence(s["n"], float(k))) > 1e-12:
                raise PageError("the chainer's two-sided answers are not the rates and count confidences of Table 6.3")
    stored = study_link(two["record"], two["compound"], record["response"]["disease_symbol"])
    w, wo = two["with"]["events"] / two["with"]["n"], two["without"]["events"] / two["without"]["n"]
    out += [f"The chainer returns exactly these: with the premise true, "
            f"({num(taken[0]['strength'])}, {num(taken[0]['confidence'], 6)}) at k = {K_VALUES[0]} and "
            f"({num(taken[1]['strength'])}, {num(taken[1]['confidence'], 6)}) at k = {K_VALUES[1]}; with the premise false, the "
            f"placebo rate {num(control[0]['strength'])} at the same confidences. The difference of the two rates is "
            f"{num(wo - w)} and their ratio {num(w / wo)} (the trial reports a hazard ratio of "
            f"{two['outcome']['effect']['value']:g}). Our stored link for the same trial is "
            f"{tv(stored['stv'][0], stored['stv'][1])}. The two forms do not share a scale: ours grades the size of the "
            f"effect, the chainer's states how often the event happens (question 2).", ""]

    # ── 7 ──
    first = figure_route["evidence"][0]
    drug_ldl = by_key[f"{first['from']}>{first['to']}"]
    ldl_study = inputs.study(pmid_of(next(i for i in drug_ldl["ids"] if pmid_of(i))))
    ldl_change = ldl_study["read"]["outcomes"][study_link(ldl_study, first["from"], first["to"])["outcome"]]["effect"]["value"]
    if any(l["strength"] != drug_ldl["strength"] for l in links if l["on_route"] and l["label"] not in (trial["label"],)
           and l["kind"] != "ChEMBLIndication"):
        raise PageError("the page says the biomarker links all sit at the floor")
    out += ["## 7. Open questions for the PLN team", "",
            f"1. **Which k, and what is one observation?** A participant, an event, a person-year, a study? "
            f"{figure_route['label']}'s confidence is {num(r800['rosuLdl']['confidence'])} or "
            f"{num(r1['rosuLdl']['confidence'])} depending on k alone (Table 4.1), and a trial's count confidence is close "
            f"to 1 under both (Table 6.1).",
            f"2. **What should the strength of a trial link be?** We store {num(trial['strength'])}, a saturating function of "
            f"the hazard ratio with a hand-set constant h. The chainer wants P(event | drug), with P(event | no drug) on "
            f"the other side (Table 6.3). How should a ranking compare drugs on that form: by the difference of the two "
            f"rates, by their ratio, or otherwise? And what should we store when a paper gives only a hazard ratio?",
            f"3. **How should a rule through a continuous biomarker be stated?** {drug_ldl['label']} says the drug changes "
            f"LDL cholesterol by {ldl_change:g}%, and the two Mendelian randomisation links say what each unit of LDL "
            f"cholesterol does to risk. We reduce all three to {num(drug_ldl['strength'])}, \"direction known\". Is there a "
            f"PLN form that keeps the amounts, or should the route be collapsed into one rule before it reaches the "
            f"chainer?",
            "4. **Where should the reliability of a source live?** Our tiers encode study design as confidence. If "
            "confidence becomes a count, should design be a separate rule (\"what a Mendelian randomisation study says is "
            "true with probability p\"), a discount on the count, or something else?",
            f"5. **Dependent evidence.** We keep one route when routes share a study. The chainer drops a route whenever a "
            f"direct rule exists (`specializes`) and revises two direct rules whatever their provenance. Is merging links "
            f"by study before the chainer sees them the intended way to express \"same study\"? And is it intended that a "
            f"route from independent studies adds nothing once a direct rule exists?",
            "6. **The unknown \"without\" side.** With it unknown, every chained conclusion is pulled toward 0.5 and its "
            "confidence collapses at k = 800. Declaring conclusions complete restores the product. Which is right for a "
            "statement such as \"LDL cholesterol is lowered\", which plainly has other causes?",
            "7. **Conditioning on an intermediate statement.** With all four routes the chainer conditions on "
            f"{code('(' + chainer.statement(ldl_routes[0]['nodes'][1], 'Neg') + ')')} and the same pair of direct rules is the "
            "conclusion of both branches (difference 5 in section 5). Is it intended that conditioning on an "
            "intermediate statement counts the same rules once per branch?", ""]

    out += ["## How this page was made", "",
            f"- The ranker's run was recorded by `python -m scripts.atlas.examples.record` (knowledge base version "
            f"`{record['engine']['kb_version'][:12]}`, engine {record['engine']['runtime']}, rule set "
            f"`{record['engine']['chain_confidence']}`) into [`recorded/rosuvastatin.json`](recorded/rosuvastatin.json). "
            f"The request was `{_request(record['request'])}`.",
            "- Study designs, sizes and effects come from `data/atlas/study_records.json`, one record per cited paper, read "
            "from its PubMed abstract.",
            f"- Tables 3.{n_tables + 3}, 4.1 and 4.2 are computed by `pln_chat/core/tv_policy.py`; nothing in them is typed.",
            "- The chainer's answers were produced by `scripts/atlas/examples/run_chainer_cases.sh` and are read from "
            "`chainer/output/`.",
            "- `python -m scripts.atlas.examples.build` writes this page; `tests/test_pln_examples.py` checks every table "
            "against the values it was generated from.", ""]
    return "\n".join(out)


def _request(request: dict) -> str:
    import json
    return json.dumps(request, sort_keys=True)

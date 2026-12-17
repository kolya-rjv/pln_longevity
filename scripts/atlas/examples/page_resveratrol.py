"""The resveratrol page: DrugAge rows that disagree, their pooling by paper into a protective and a harmful side, and how
much of the net is decided by bookkeeping (where a row that reports no change is filed, and which species are kept).

Every figure is read from recorded/resveratrol.json or the chainer's saved answers, or computed from those by
`core.tv_policy`; a sentence that depends on a figure is written only after the figure has been checked.
"""
from __future__ import annotations

import json
from typing import Any

from . import chainer
from .common import K_VALUES
from .page_rapamycin import _measure, _short, _step_cell
from .render import PageError, atoms_block, chainer_cells, chainer_versions, code, count, num, policies, policy_name, table, tv, tvp

SPECIES = {"Drosophila_melanogaster": "fruit fly", "Caenorhabditis_elegans": "nematode worm",
           "Anastrepha_ludens": "Mexican fruit fly", "Saccharomyces_cerevisiae": "baker's yeast", "Mus_musculus": "mouse",
           "Nothobranchius_guentheri": "killifish", "Daphnia_pulex": "water flea", "Anopheles_stephensi": "mosquito",
           "Aedes_aegypti": "mosquito", "Caenorhabditis_briggsae": "nematode worm", "Nothobranchius_furzeri": "killifish",
           "Apis_mellifera": "honey bee"}
SIGNIFICANCE = {"Significant": "yes", "NotSignificant": "no", "Unreported": "not reported", None: "not reported"}
VERDICT = {"protective": "protective", "harmful": "harmful", "no_effect": "`no_effect`"}
CONVENTIONS = {"both": "on both sides", "neither": "on neither side", "protective": "on the protective side only"}
SIDE = {"Neg": "protective", "Pos": "harmful"}


def signed(x: float) -> str:
    return ("+" if x >= 0 else "−") + num(abs(x))


def _species(name: str) -> str:
    latin = name.replace("_", " ")
    return f"{latin} ({SPECIES[name]})" if name in SPECIES else latin


def _side(variant: dict, sign: str) -> Any:
    return next((s for s in variant["sides"] if s["sign"] == sign), None)


def _weight(c: float) -> float:
    return c / (1.0 - c)


def side_sums(members: list) -> dict:
    """What revision does with one side, written out: the weights, their sum, the weighted strengths."""
    ws = [_weight(m["confidence"]) for m in members]
    total = sum(ws)
    weighted = sum(w * m["strength"] for w, m in zip(ws, members))
    zero = sum(w for w, m in zip(ws, members) if m["change_percent"] == 0)
    return {"papers": len(members), "zero_papers": sum(1 for m in members if m["change_percent"] == 0), "W": total,
            "weighted": weighted, "strength": weighted / total, "confidence": total / (total + 1.0), "zero_weight": zero}


def policy_net(variant: dict, policy: Any, definition: tuple) -> dict:
    """Each side's pooled link followed by the definition `Lifespan -> Mortality`, valued by `policy`, and the net."""
    out = {}
    for sign in ("Neg", "Pos"):
        side = _side(variant, sign)
        out[sign] = None if side is None else policy.route([(side["strength"], side["confidence"]), definition])
    out["net"] = (out["Neg"].value if out["Neg"] else 0.0) - (out["Pos"].value if out["Pos"] else 0.0)
    return out


def _member_rows(members: list, constants: dict) -> list:
    total = sum(_weight(m["confidence"]) for m in members)
    rows = []
    for m in members:
        w = _weight(m["confidence"])
        rows.append([_short(m["paper"]), _species(m["species"]) + (", ITP" if m["itp"] else ""), m["rows_of_paper"],
                     _short(m["row"]), f"{m['change_percent']:g}", SIGNIFICANCE[m["significance"]],
                     f"{code(m['tier'])} {num(m['tier_confidence'])} × {num(m['gate'])}", tv(m["strength"], m["confidence"]),
                     num(w), f"{100.0 * w / total:.1f}%"])
    return rows


MEMBER_HEADER = ["Paper (PMID)", "Animal", "Rows in the paper", "Representative row", "Change, %", "Significant",
                 "Tier × gate", "(s, c)", "Weight w", "Share of W"]


def resveratrol_page(inputs: Any, answers: dict, spike: dict) -> str:
    record = inputs.records["resveratrol"]
    item, constants, fold = record["item"], record["constants"], record["fold"]
    rows, variants = record["drugage_rows"], record["fold_variants"]
    drugage, tiers = constants["drugage"], constants["tiers"]
    half, gates, discount = drugage["lifespan_half_saturation"], drugage["significance_gates"], drugage["chain_discount"]
    by = {(v["scope"], v["zero_rows"]): v for v in variants}
    scopes = list(dict.fromkeys(v["scope"] for v in variants))
    all_scope, mice_scope = scopes[0], scopes[1]
    base, mice = by[(all_scope, fold["zero_rows"])], by[(mice_scope, fold["zero_rows"])]
    prot, harm = _side(base, "Neg"), _side(base, "Pos")
    net = base["net"]
    pools = {i["sign"]: i for i in fold["items"]}
    sums = {sign: side_sums(pools[sign]["members"]) for sign in ("Neg", "Pos")}
    routes = {r["sign"]: r for r in item["animal_lifespan"]["routes"]}
    definition = (routes["Neg"]["evidence"][2]["strength"], routes["Neg"]["evidence"][2]["confidence"])
    translation = routes["Neg"]["evidence"][1]
    pols = policies(constants)

    # what the prose states as fact, checked first
    for sign in ("Neg", "Pos"):
        s = sums[sign]
        if abs(s["strength"] - pools[sign]["strength"]) > 1e-9 or abs(s["confidence"] - pools[sign]["confidence"]) > 1e-9:
            raise PageError("the written-out sums do not give the fold's pooled value")
        if abs(pools[sign]["strength"] - _side(base, sign)["strength"]) > 1e-12:
            raise PageError("the default fold variant is not the fold the ranker chained")
    if abs(net["score"] - (prot["strength"] * prot["confidence_discounted"] - harm["strength"] * harm["confidence_discounted"])) > 1e-12:
        raise PageError("the net is not the difference of the two sides")
    nets = {c: by[(all_scope, c)]["net"]["score"] for c in CONVENTIONS}
    if not (nets["both"] > 0 and nets["neither"] > 0 and nets["protective"] < 0):
        raise PageError("the sign of the net does not change with the convention as the page says")
    if mice["net"]["direction"] != "no_effect" or _side(mice, "Pos") is not None or any(r["significance"] != "NotSignificant" for r in rows if r["species"] == mice["species"]):
        raise PageError("the mouse rows are not the all-null, not-significant case the page describes")
    mouse_side = _side(mice, "Neg")
    if len(mouse_side["members"]) != 2 or abs(2 * mouse_side["strength"] - max(m["strength"] for m in mouse_side["members"])) > 1e-9:
        raise PageError("the mouse pool is not two equally weighted papers, one of them a null")
    if abs(constants["hop_discount"] - discount) > 1e-12:
        raise PageError("the fold's discount and the ranker's hop discount differ; the page treats them as one number")

    up, down, zero = base["rows_up"], base["rows_down"], base["rows_zero"]
    out = ["<!-- GENERATED by scripts/atlas/examples/build.py from docs/pln_examples/recorded/. Do not edit by hand. -->", "",
           "# Resveratrol: when the experiments disagree, bookkeeping decides the sign", "",
           "This page follows resveratrol from its lifespan experiments in DrugAge to one net score, names the rule used at "
           "each step, and then changes two pieces of bookkeeping to show what they do to the answer: where an experiment "
           "that found no change is filed, and which species are kept. It is written for readers who know PLN and know "
           "neither our code nor the biology, and it can be read without the other pages. Every figure is produced by "
           "code from a recorded run and from the chainer's saved answers; none was typed by hand (the last section says "
           "how).", "",
           "Three terms are used throughout:", "",
           "- A **truth value** is a pair (strength, confidence), written (s, c). Our strength is a graded \"how much\" "
           "between 0 and 1, not a probability.",
           "- A **side** is all the evidence of one compound in one direction: the *protective* side (lifespan went up, so "
           "mortality goes down) or the *harmful* side (lifespan went down).",
           "- The **net** of a compound is its protective side minus its harmful side, each side counted as strength × "
           "confidence.", ""]

    # ── 1 ──
    out += ["## 1. The question and today's answer", "",
            f"**Question.** DrugAge, a public database of lifespan experiments, holds {count(base['rows'])} rows for "
            f"resveratrol from {count(base['papers'])} papers in {count(base['species_count'])} species. They do not agree: "
            f"lifespan went up in {count(up)} rows, down in {count(down)}, and did not change at all in {count(zero)}. What "
            f"do they say together, and how much of that answer is evidence and how much is bookkeeping?", ""]
    p_r, h_r = item["protective"], item["harmful"]
    out += table("1.1", "Today's answer, in the two places that give one.",
                 ["Where", "Protective side (s, c)", "Harmful side (s, c)", "Net", "Rank"],
                 [["The DrugAge ranking: the pooled rows and one discount (sections 2 and 3)",
                   tv(prot["strength"], prot["confidence_discounted"]), tv(harm["strength"], harm["confidence_discounted"]),
                   signed(net["score"]), "not recorded here"],
                  ["The ranker, for a request about cardiovascular disease: the same pools, then the step from animals to "
                   "humans", tv(p_r["strength"], p_r["confidence"]), tv(h_r["strength"], h_r["confidence"]),
                   signed(item["score"]),
                   f"{item['rank']} of {count(record['pool']['size'])} scored candidates; {item['section_rank']} of "
                   f"{count(record['pool']['in_section'])} among the investigational compounds"]])
    out += [f"The two rows pool the same papers into the same strengths. They differ in confidence because the ranker adds "
            f"one more link, from animal lifespan to human lifespan, at {tv(translation['strength'], translation['confidence'])}; "
            f"the rapamycin page walks through that link. This page follows the first row, which is the worked example of "
            f"our database document.", "",
            f"**What this case shows.** The net is {signed(nets['both'])} with a row of no change filed on both sides (what "
            f"we do today), {signed(nets['protective'])} with it filed on the protective side only, and "
            f"{signed(nets['neither'])} with it left out. The data are the same in all three. With mice alone the net is "
            f"{signed(mice['net']['score'])} and the ranking's own label is {VERDICT[mice['net']['direction']]}.", ""]

    # ── 2 ──
    example = next(r for r in rows if r["row"] == _side(mice, "Neg")["members"][-1]["row"])
    out += ["## 2. The rows", "",
            f"A DrugAge row is one experiment: a compound, a species, a dose, and the change of average lifespan against "
            f"the control group. This is row {_short(example['row'])}, a mouse experiment of the Interventions Testing Program "
            f"(ITP), a programme of the US National Institute on Aging that tests compounds in several laboratories at once:", ""]
    out += atoms_block([("\n".join(example["atoms"]), None)])
    itp_tier = next(r["tier"] for r in rows if r["itp"])
    out += ["Each row gets its own truth value:", "",
            f"- **Strength** = |Δ| / (|Δ| + {half:g}), where Δ is the reported change of average lifespan in percent. A change of "
            f"{half:g}% gives 0.50, and a change of zero gives 0. The {half:g} is set by hand.",
            f"- **Confidence** = a tier constant × a significance gate. A *tier* is one of our {len(tiers)} evidence "
            f"categories, each with one hand-set confidence. An ITP row has the tier {code(itp_tier)} or `ITP_Positive`, both "
            f"{num(tiers[itp_tier]['value'])}, and no gate. Any other row takes its tier from the animal (Table 2.1) and a gate "
            f"of {num(gates['Significant'])} for a significant result, {num(gates['Unreported'])} when significance is not "
            f"reported and {num(gates['NotSignificant'])} for a non-significant one.",
            "- **Direction** = the sign of Δ. A positive change goes to the protective side, a negative one to the harmful "
            "side. A change of exactly zero has no sign; section 4 is about that.", ""]
    species_rows = []
    for name in sorted({r["species"] for r in rows}, key=lambda n: (-sum(1 for r in rows if r["species"] == n), n)):
        mine = [r for r in rows if r["species"] == name]
        tier_names = sorted({r["tier"] for r in mine})
        species_rows.append([_species(name), count(len(mine)), count(len({r["paper"] for r in mine})),
                             count(sum(1 for r in mine if r["change_percent"] > 0)),
                             count(sum(1 for r in mine if r["change_percent"] < 0)),
                             count(sum(1 for r in mine if r["change_percent"] == 0)),
                             "; ".join(f"{code(t)} {num(tiers[t]['value'])}" for t in tier_names)])
    out += table("2.1", f"The {count(base['rows'])} rows by species.",
                 ["Species", "Rows", "Papers", "Lifespan up", "Lifespan down", "No change", "Tier and its confidence"], species_rows)
    mouse_rows = [r for r in rows if r["species"] == mice["species"]]
    reps = {m["row"] for m in _side(mice, "Neg")["members"]}
    out += table("2.2", f"The {len(mouse_rows)} mouse rows, all from the ITP. A star marks the row that stands for its paper in "
                        f"the pooling.",
                 ["Row", "Paper (PMID)", "Sex", "Dose", "Age at start", "Change of average lifespan, %", "Significance", "(s, c)"],
                 [[_short(r["row"]) + (" ★" if r["row"] in reps else ""), _short(r["paper"]), r["sex"].lower(), _measure(r["dose"]),
                   _measure(r["age_at_start"]), f"{r['change_percent']:g}", SIGNIFICANCE[r["significance"]],
                   tv(r["strength"], r["confidence"])] for r in mouse_rows])
    out += ["*Sources and sizes.* DrugAge gives a PubMed id for each row and no group sizes. Our study records, which "
            "supply the DOI links on the other pages, cover the papers that stored links cite; DrugAge papers are not among "
            "them. So the papers are named here by PubMed id only, and no experiment on this page has a size.", ""]

    # ── 3 ──
    biggest = max(pools["Neg"]["members"] + pools["Pos"]["members"], key=lambda m: m["rows_of_paper"])
    in_both = sorted(set(pools["Neg"]["papers"]) & set(pools["Pos"]["papers"]))
    out += ["## 3. The pooling, step by step", "",
            "*Fold* is our name for pooling a compound's rows. Five steps; the rule behind each is named, and only one of "
            "them is a PLN rule.", "",
            "1. **Direction** (ours). Each row goes to the protective or the harmful side by the sign of its change. A row "
            f"with a change of exactly zero goes to both sides, at strength 0 and its own confidence (the convention "
            f"{code(fold['zero_rows'])}).",
            "2. **One row per paper and side** (ours). Rows of one paper are not independent, so the unit of evidence is the "
            "paper. Each paper contributes one representative row to a side: an ITP row before any other, then a "
            "significant result before an unreported or non-significant one, then the row with the median change (the "
            "lower of two).",
            "3. **Revision** (the PLN library's `Truth_Revision`). The representatives of one side are merged: "
            "w = c / (1 − c), s = Σ w·s / Σ w, c = W / (W + 1) with W = Σ w. The two sides are never merged with each other.",
            f"4. **Discount** (ours). Each side's confidence is multiplied by {num(discount)} for the step from lifespan to "
            f"mortality.",
            "5. **Net** (ours). Protective strength × confidence minus harmful strength × confidence.", "",
            f"{count(len(pools['Neg']['papers']))} papers have a representative on the protective side and "
            f"{count(len(pools['Pos']['papers']))} on the harmful side; {count(len(in_both))} are on both, which accounts for "
            f"all {count(base['papers'])}. The paper with the most rows, PMID {_short(biggest['paper'])}, has "
            f"{count(biggest['rows_of_paper'])} rows and still counts once per side.", ""]
    out += table("3.1", f"Step 3 on the protective side: one representative row per paper, {len(pools['Neg']['members'])} papers.",
                 MEMBER_HEADER, _member_rows(pools["Neg"]["members"], constants))
    out += table("3.2", f"Step 3 on the harmful side: {len(pools['Pos']['members'])} papers.",
                 MEMBER_HEADER, _member_rows(pools["Pos"]["members"], constants))
    sp, sh = sums["Neg"], sums["Pos"]
    out += table("3.3", "Steps 3 to 5 in numbers.",
                 ["Quantity", "Protective side", "Harmful side"],
                 [["Papers", count(sp["papers"]), count(sh["papers"])],
                  ["of them represented by a row of no change", count(sp["zero_papers"]), count(sh["zero_papers"])],
                  ["Total weight, W = Σ w", num(sp["W"]), num(sh["W"])],
                  ["Weight of the rows of no change", f"{num(sp['zero_weight'])} ({100 * sp['zero_weight'] / sp['W']:.1f}% of W)",
                   f"{num(sh['zero_weight'])} ({100 * sh['zero_weight'] / sh['W']:.1f}% of W)"],
                  ["Σ w·s", num(sp["weighted"]), num(sh["weighted"])],
                  ["Pooled strength, Σ w·s / W", num(prot["strength"]), num(harm["strength"])],
                  ["Pooled confidence, W / (W + 1)", num(prot["confidence"]), num(harm["confidence"])],
                  [f"Confidence after the {num(discount)} discount", num(prot["confidence_discounted"]), num(harm["confidence_discounted"])],
                  ["Strength × confidence", num(prot["strength"] * prot["confidence_discounted"]),
                   num(harm["strength"] * harm["confidence_discounted"])]])
    out += [f"The net is {num(prot['strength'] * prot['confidence_discounted'])} − "
            f"{num(harm['strength'] * harm['confidence_discounted'])} = {signed(net['score'])}. The protective side wins, so the "
            f"ranking reports its confidence, {num(net['confidence'])}, and a final strength of net / confidence = "
            f"{num(net['strength'])}.", "",
            f"One line of Table 3.3 matters for what follows. On the harmful side, {100 * sh['zero_weight'] / sh['W']:.1f}% of "
            f"the weight belongs to rows that found no change. They add nothing to Σ w·s and they raise W, so they pull "
            f"the harmful strength down and its confidence up.", ""]

    # ── 4 ──
    out += ["## 4. The bookkeeping: where a row of no change is filed, and which species are kept", "",
            f"{count(zero)} of the {count(base['rows'])} rows report a change of exactly zero. The sign rule of step 1 has no "
            f"place for them, so a convention has to choose. The fold knows three:", "",
            f"- {code('both')} (today's default): a null is evidence of no effect either way, so it counts on both sides at "
            f"strength 0.",
            f"- {code('protective')}: the null is filed with the non-negative changes, on the protective side only. This is "
            f"what a sign rule without a zero does by itself, and what the ranking did earlier.",
            f"- {code('neither')}: the null is left out of both pools.", ""]
    conv_rows = []
    for c in CONVENTIONS:
        v = by[(all_scope, c)]
        ps, hs = side_sums(_side(v, "Neg")["members"]), side_sums(_side(v, "Pos")["members"])
        p, h = _side(v, "Neg"), _side(v, "Pos")
        conv_rows.append([code(c), f"{ps['papers']} ({ps['zero_papers']})", tv(p["strength"], p["confidence_discounted"]),
                          f"{hs['papers']} ({hs['zero_papers']})", tv(h["strength"], h["confidence_discounted"]),
                          signed(v["net"]["score"]), VERDICT[v["net"]["direction"]]])
    out += table("4.1", "All species, the same rows under each convention. Papers: how many are on the side, and in brackets "
                        "how many of them are represented by a row of no change. Truth values are after the discount.",
                 ["A row of no change counts", "Protective: papers", "Protective (s, c)", "Harmful: papers", "Harmful (s, c)",
                  "Net", "The ranking's label"], conv_rows)
    hb, hp = _side(by[(all_scope, "both")], "Pos"), _side(by[(all_scope, "protective")], "Pos")
    pb, pn = _side(by[(all_scope, "both")], "Neg"), _side(by[(all_scope, "neither")], "Neg")
    heavy = max((m for m in pools["Pos"]["members"] if m["change_percent"] == 0), key=lambda m: m["confidence"])
    heavy_share = 100.0 * _weight(heavy["confidence"]) / sums["Pos"]["W"]
    out += [f"The sign of the net changes with the convention. The reason is in the harmful side. With the nulls on both "
            f"sides its strength is {num(hb['strength'])}; without them it is {num(hp['strength'])}. The papers that found a "
            f"shortening are few and their weights small, and one paper that found no change, the ITP mouse paper PMID "
            f"{_short(heavy['paper'])}, holds {heavy_share:.1f}% of that side's weight and dilutes them. "
            f"Under {code('protective')} the nulls dilute the protective side only (its strength is {num(pb['strength'])} "
            f"with them and {num(pn['strength'])} without), the harmful side keeps its undiluted strength, and the harmful "
            f"side wins.", ""]
    m_side = _side(mice, "Neg")
    by_paper: dict = {}
    for r in mouse_rows:
        by_paper.setdefault(r["paper"], []).append(r)
    out += ["**Mice only.** A question about mammals would keep the mouse rows and nothing else.", ""]
    out += table("4.2", f"The pooling of the {len(m_side['members'])} mouse papers (convention {code(fold['zero_rows'])}).",
                 ["Paper (PMID)", "Changes reported, %", "Representative row", "(s, c)", "Weight w"],
                 [[_short(m["paper"]), ", ".join(f"{r['change_percent']:g}" for r in by_paper[m["paper"]]),
                   f"{_short(m['row'])}: {m['change_percent']:g}%", tv(m["strength"], m["confidence"]), num(_weight(m["confidence"]))]
                  for m in m_side["members"]])
    ms = side_sums(m_side["members"])
    out += [f"Revision gives ({num(ms['weighted'])} / {num(ms['W'])}, {num(ms['W'])} / {num(ms['W'] + 1)}) = "
            f"{tv(m_side['strength'], m_side['confidence'])}. After the discount the confidence is "
            f"{num(m_side['confidence_discounted'])}, and with no harmful side the net is {num(m_side['strength'])} × "
            f"{num(m_side['confidence_discounted'])} = {signed(mice['net']['score'])}. The ranking labels the result "
            f"{VERDICT[mice['net']['direction']]}, because every row behind it is marked not significant. So the same "
            f"compound has a positive net and a label that says nothing was found: the paper that found no change at all "
            f"halves the strength, and treating the two papers as independent raises the confidence from "
            f"{num(m_side['members'][0]['confidence'])} to {num(m_side['confidence'])}.", ""]
    scope_rows = []
    for scope in scopes:
        for c in CONVENTIONS:
            v = by[(scope, c)]
            p, h = _side(v, "Neg"), _side(v, "Pos")
            scope_rows.append([scope, code(c), count(v["rows"]), count(v["papers"]), count(v["species_count"]),
                               tv(p["strength"], p["confidence_discounted"]) if p else "none",
                               tv(h["strength"], h["confidence_discounted"]) if h else "none",
                               signed(v["net"]["score"]), VERDICT[v["net"]["direction"]]])
    out += table("4.3", "All species beside mice only, under each convention. Truth values are after the discount.",
                 ["Rows kept", "A row of no change counts", "Rows", "Papers", "Species", "Protective (s, c)", "Harmful (s, c)",
                  "Net", "The ranking's label"], scope_rows)
    mn = by[(mice_scope, "neither")]
    out += [f"Two things to read off. With mice alone the convention cannot change the sign, because no mouse row is "
            f"negative, but leaving the nulls out moves the net from {signed(mice['net']['score'])} to "
            f"{signed(mn['net']['score'])}: the experiment that found nothing disappears. And the all-species net of "
            f"{signed(nets['both'])} rests mostly on worms, flies and yeast; the {len(mouse_rows)} mouse rows, the only "
            f"mammals, say close to nothing.", ""]

    # ── 5 ──
    leak = constants["leak"]
    out += ["## 5. The conclusion under each rule set", "",
            "Steps 4 and 5 are ours. To compare rule sets we write step 4 as what it is, a chain of two links: the pooled "
            f"link of a side, then the definition that a longer life is lower mortality, `Lifespan` → `Mortality` at "
            f"{tv(*definition)}. Each rule set values that chain for each side, and the net is taken as before.", "",
            f"- `legacy`: strengths multiply, confidences multiply, and each link after the first costs {num(discount)}. This "
            f"is steps 4 and 5 exactly.",
            f"- `libpln`: the PLN library's Modus Ponens, s = f1·f2 + {num(leak)}·(1 − f1), c = c1·c2.",
            "- `uptake_v1`: the deduction policy of Khellar Crawford's \"Confidence at Uptake\" draft. A rule that does not "
            "say what holds without its premise gives a range of strengths; the net uses the lower end.",
            "- `beta_variance`: a Python port of Roman Treutlein's formulas in PeTTaChainer. A confidence c stands for a "
            f"count n = c·k / (1 − c). The rule's unknown \"without\" side enters as (0.5, 0). Shown at k = {K_VALUES[0]}, the "
            f"chainer's default, and at k = {K_VALUES[1]}.", ""]
    valued = [policy_net(base, p, definition) for p in pols]
    if abs(valued[0]["net"] - net["score"]) > 1e-12:
        raise PageError("`legacy` does not reproduce the fold's net")
    out += table("5.1", f"All species, convention {code(fold['zero_rows'])}: each side's conclusion about mortality and the net.",
                 ["Rule set", "Protective side", "Harmful side", "Net"],
                 [[policy_name(p), _step_cell(v["Neg"].steps[-1]), _step_cell(v["Pos"].steps[-1]), signed(v["net"])]
                  for p, v in zip(pols, valued)])
    columns = [(all_scope, c) for c in CONVENTIONS] + [(mice_scope, fold["zero_rows"])]
    grid = [[policy_net(by[key], p, definition)["net"] for key in columns] for p in pols]
    out += table("5.2", "The net under each rule set and each piece of bookkeeping.",
                 ["Rule set"] + [f"All species, {code(c)}" for c in CONVENTIONS] + [f"Mice only, {code(fold['zero_rows'])}"],
                 [[policy_name(p), *[signed(x) for x in line]] for p, line in zip(pols, grid)])
    beta = [v for p, v in zip(pols, valued) if p.name == "beta_variance"]
    if not all(line[0] > 0 > line[2] for line in grid) or min(beta[0]["Neg"].strength, beta[0]["Pos"].strength) <= 0.5:
        raise PageError("the rule sets do not all show the change of sign, or a side stays below one half under beta_variance")
    also = [(policy_name(p), line[1]) for p, line in zip(pols, grid) if line[1] < 0]
    out += [f"The change of sign between {code('both')} and {code('protective')} appears under every rule set: it is made "
            f"before any rule is applied. "
            + ("".join(f"Under {name} the net with the nulls left out is negative as well ({signed(x)}). " for name, x in also))
            + f"Under `beta_variance` the definition is not neutral: the unknown \"without\" side lifts the protective strength "
            f"from {num(prot['strength'])} to {num(beta[0]['Neg'].strength)} and the harmful one from {num(harm['strength'])} to "
            f"{num(beta[0]['Pos'].strength)}, so both sides say \"more likely than not\" and the net is their small difference.", ""]
    ranks = record["policy_ranks"]
    out += table("5.3", f"The ranker's answer for the cardiovascular request under each rule set (the chain of Table 1.1, "
                        f"second row), in the list of {count(record['pool']['size'])} candidates.",
                 ["Rule set", "Score", "Rank", f"Rank among the {count(record['pool']['in_section'])} investigational compounds"],
                 [[policy_name(p["policy"]), signed(p["score"]), p["rank"], p["section_rank"]] for p in ranks])

    # ── 6 ──
    versions = chainer_versions(answers)
    out += ["## 6. The same pooling in PeTTaChainer", "",
            f"PeTTaChainer is Roman Treutlein's chainer. We gave it step 3 only: each side's representatives as separately "
            f"named facts about one statement, and the two mouse papers on their own, in an installed copy (PeTTaChainer "
            f"commit `{versions['PeTTaChainer'][:7]}`, PeTTa `{versions['PeTTa'][:7]}`) at k = {K_VALUES[0]} and k = "
            f"{K_VALUES[1]}. The case file is [`chainer/cases/resveratrol.metta`](chainer/cases/resveratrol.metta); the "
            f"answers are in [`chainer/output/`](chainer/output/). The last row is the fourth case of our earlier spike, "
            f"which was this mouse pool with the second strength typed to four decimals.", ""]
    crow = []
    for sign in ("Neg", "Pos"):
        crow.append([code(chainer.RESVERATROL_CASES[sign]), f"the {len(pools[sign]['members'])} papers of the {SIDE[sign]} side",
                     code(chainer.RESVERATROL_STATEMENTS[sign]), tv(pools[sign]["strength"], pools[sign]["confidence"]),
                     *chainer_cells(answers, chainer.RESVERATROL_CASES[sign], chainer.RESVERATROL_STATEMENTS[sign], chainer)])
    crow.append([code("resvMice"), f"the {len(m_side['members'])} mouse papers", code("MouseLifespanRaised"),
                 tv(m_side["strength"], m_side["confidence"]), *chainer_cells(answers, "resvMice", "MouseLifespanRaised", chainer)])
    crow.append([f"{code('case4')} of the spike", "the same two papers, as typed there", code("ResveratrolExtendsMouseLifespan"),
                 tv(m_side["strength"], m_side["confidence"]),
                 *chainer_cells(spike, "case4", "ResveratrolExtendsMouseLifespan", chainer)])
    out += table("6.1", "PeTTaChainer's answers beside our fold, before the discount.",
                 ["Case", "Facts given", "Statement asked", "Our fold"] + [f"Chainer, k = {k}" for k in K_VALUES]
                 + ["How the chainer derived it"], crow)
    out += ["The chainer and the fold agree on revision, at both k: revision adds counts, and k cancels when the inputs "
            "are confidences. Everything else on this page is outside the chainer:", "",
            "1. **Direction.** The chainer has no sign. We made two statements, one per side, and it has no rule that "
            "relates \"lifespan raised\" to \"lifespan lowered\".",
            "2. **The null.** The facts we gave it already contain the convention: a paper that found no change is a fact "
            "of strength 0 on both statements. The chainer would revise whatever pools we formed.",
            "3. **The unit.** It would revise all rows of one paper just as readily. Choosing the paper, and one row "
            "within it, is done before the chainer sees anything.",
            "4. **The net.** Subtracting one side from the other is not a rule of the chainer.", ""]

    # ── 7 ──
    out += ["## 7. Open questions for the PLN team", "",
            f"1. **What is a reported null evidence of?** We file a change of zero on both sides at strength 0. The sign of "
            f"the net depends on that choice ({signed(nets['both'])}, {signed(nets['protective'])}, {signed(nets['neither'])}). "
            f"Should a null be evidence about a third statement, \"no effect\", and how would that statement meet the "
            f"other two?",
            "2. **Two sides or one?** We keep \"raises lifespan\" and \"lowers lifespan\" as separate statements and "
            "subtract. Should there be one statement with one truth value per compound and species, so that a null pulls "
            "the strength toward the middle and a harmful result pulls it below?",
            "3. **Is there a rule for the net?** Strength × confidence of one side minus the other is our arithmetic. What "
            "does PLN offer for evidence for and against the same conclusion?",
            f"4. **Independence.** We treat papers as independent, and that alone lifts the mouse confidence from "
            f"{num(m_side['members'][0]['confidence'])} to {num(m_side['confidence'])} for two reports of one programme. When "
            f"is revision the right rule for two papers?",
            f"5. **Pooling across species.** One pool holds {count(base['species_count'])} species, weighted by tier. Should "
            f"each species be pooled alone and carried to humans by its own rule? Mice alone give "
            f"{signed(mice['net']['score'])} where all species give {signed(nets['both'])}.",
            "6. **Which row stands for a paper?** Ours is the row with the median change, the lower of two. Should every "
            "row of a paper enter, with the dependence between them stated?",
            f"7. **A weight without a size.** {heavy_share:.1f}% of the harmful side's weight is one mouse paper that found "
            f"no change, and that weight is a tier constant. DrugAge has no group sizes. What should a count-based "
            f"confidence use for an experiment whose size is not recorded?",
            f"8. **A label beside a score.** The mouse result has a positive net and the label "
            f"{VERDICT[mice['net']['direction']]}. Should significance act on the truth value itself and not on a label "
            f"next to it?", ""]

    # ── how ──
    out += ["## How this page was made", "",
            f"- The run was recorded by `python -m scripts.atlas.examples.record` (knowledge base version "
            f"`{record['engine']['kb_version'][:12]}`, engine {record['engine']['runtime']}, rule set "
            f"`{record['engine']['chain_confidence']}`) into [`recorded/resveratrol.json`](recorded/resveratrol.json). The "
            f"request was `{json.dumps(record['request'], sort_keys=True)}`.",
            "- The rows, each side's members and the fold under each convention and for mice alone are recorded from "
            "`pln_chat/ontology/drugage_fold.py` (`fold_compound` with `zero_rows`), and the recorder checks that the default "
            "fold is the link the ranker chained.",
            "- Tables 5.1 and 5.2 are computed by `pln_chat/core/tv_policy.py`; nothing in them is typed.",
            "- The chainer's answers were produced by `scripts/atlas/examples/run_chainer_cases.sh` and are read from "
            "`chainer/output/`; the spike's answer is read from `docs/pettachainer_spike/output/`.",
            "- `python -m scripts.atlas.examples.build` writes this page; `tests/test_pln_examples.py` checks every table "
            "against the values it was generated from.", ""]
    return "\n".join(out)

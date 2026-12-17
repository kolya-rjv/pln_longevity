"""The GenAge page: what one gene's records state, what we store for them, what the engine can and cannot answer, and a
proposal for the fields a record would need before a truth value can be derived from it.

Every figure is read from recorded/genage.json (written by `record_genage`) or computed from it by `core.tv_policy`; the
step from animal lifespan to human mortality is taken from the recorded rapamycin run, where the ranker applies it.
"""
from __future__ import annotations

from typing import Any

from .common import K_VALUES
from .render import PageError, atoms_block, code, count, num, policies, policy_name, table, tv, tvp

ROLE_SIGN = {"Pro-Longevity": "Pos", "Anti-Longevity": "Neg"}
SIGN_WORDS = {"Pos": "more of the first gives more of the second", "Neg": "more of the first gives less of the second"}
ORGANISMS = {"Mus musculus": "mouse"}
HUMAN_FIELDS = {"GenAge ID": "the record's number in the human table", "symbol": "the gene's official human symbol",
                "name": "the gene's name", "entrez gene id": "its id in NCBI's gene database",
                "uniprot": "its protein's entry in UniProt", "why": "the curators' reasons for listing the gene"}
MODEL_FIELDS = {"GenAge ID": "the record's number in the model-organism table", "symbol": "the gene's symbol in that organism",
                "name": "the gene's name", "organism": "the species the experiments were done in",
                "entrez gene id": "the id of that species' gene, not of the human gene",
                "avg lifespan change (max obsv)": "the largest change of average lifespan observed, in percent",
                "lifespan effect": "what happened to lifespan when the gene was manipulated",
                "longevity influence": "the curators' reading of the gene's own role"}


def _step_cell(step: dict) -> str:
    rng = step.get("strength_range")
    if rng and rng[0] != rng[1]:
        return f"{num(rng[0])} to {num(rng[1])}, {num(step['confidence'])}"
    return tv(step["strength"], step["confidence"])


def _sign_of(signs: list) -> str:
    return "Neg" if sum(1 for s in signs if s == "Neg") % 2 else "Pos"


def proposal(record: dict, rapamycin: dict) -> dict:
    """The links the proposal would derive for the gene, and the constants they rest on. Shared with the test."""
    lifts = record["lift"]
    models = record["source"]["models"]["records"]
    if len(lifts) != 1 or len(models) != 1:
        raise PageError("the page is written for a gene with one model-organism record that states a size")
    lift, model = lifts[0], models[0]["record"]
    animal = (rapamycin["item"].get("animal_lifespan") or {}).get("routes") or ()
    if not animal or len(animal[0]["evidence"]) != 3:
        raise PageError("the rapamycin record has no animal-lifespan route of three links to take the last two from")
    m2, m3 = animal[0]["evidence"][1], animal[0]["evidence"][2]
    walk = record["ranker"]["mechanism_walk"]["links"]
    drug = next((l for l in walk if l["to"] == record["node"]), None)
    if drug is None:
        raise PageError(f"the recorded run has no link from the compound to {record['node']}")
    g1 = {"from": record["node"], "to": m2["from"], "sign": ROLE_SIGN[model["longevity influence"]],
          "strength": lift["strength"], "confidence": lift["confidence"]}
    gene_chain = [g1, m2, m3]
    return {"g1": g1, "m2": m2, "m3": m3, "drug": drug, "lift": lift, "gene_chain": gene_chain, "drug_chain": [drug, *gene_chain],
            "gene_sign": _sign_of([l["sign"] for l in gene_chain]), "drug_sign": _sign_of([l["sign"] for l in [drug, *gene_chain]])}


def _tvs(chain: list) -> list:
    return [(l["strength"], l["confidence"]) for l in chain]


def genage_page(inputs: Any) -> str:
    record = inputs.genage
    rapamycin = inputs.records["rapamycin"]
    gene, node = record["gene"], record["node"]
    src, counts = record["source"], record["source"]["counts"]
    human = src["human"]["record"]
    model_entry = src["models"]["records"]
    reasons = [t.strip() for t in human["why"].split(",") if t.strip()]
    cal = record["calibration"]
    ranker = record["ranker"]
    item, compound = ranker["item"], ranker["compound"]
    constants = ranker["constants"]
    tiers = constants["tiers"]
    prop = proposal(record, rapamycin)
    model = model_entry[0]["record"]
    mouse = model["symbol"]
    organism = ORGANISMS.get(model["organism"], model["organism"])
    lift, g1, m2, m3, drug = prop["lift"], prop["g1"], prop["m2"], prop["m3"], prop["drug"]
    pols = policies(constants)

    # what the prose below states as fact, checked before it is written
    if len(reasons) != 1:
        raise PageError("the page is written for a human record with one stated reason")
    weight = max(cal["table"][r]["value"] for r in reasons)
    used = {s: u for s, u in cal["uses"].items() if u}
    if set(used) - {"InvolvesGene"} or any(u["in_ranker_stack"] for us in used.values() for u in us):
        raise PageError("a rule uses the selection-basis table or a GenAge predicate; the page says none does")
    if any(record["stack"]["genage_atoms"].values()):
        raise PageError("the ranker's stack holds GenAge atoms; the page says it holds none")
    if item["harmful"] is not None or len(item["routes"]) != 1 or ranker["mechanism_walk"]["ends"] != [node]:
        raise PageError("the recorded run is not the one the page describes: one direct route, the mechanism link ending at the gene")
    if prop["gene_sign"] != "Pos" or prop["drug_sign"] != "Pos" or drug["sign"] != "Pos":
        raise PageError("the page is written for a gene whose activity lowers lifespan and a drug that raises its activity")
    if ranker["response"]["relevance"].get("cause_of_death") or ranker["engine"].get("mortality_in_score"):
        raise PageError("the recorded request lets mortality routes into the score; the page says it does not")

    out = ["<!-- GENERATED by scripts/atlas/examples/build.py from docs/pln_examples/recorded/. Do not edit by hand. -->", "",
           f"# GenAge and one gene, {gene}: what a record carries today and what it would need", "",
           f"GenAge is the gene database of the Human Ageing Genomic Resources: one table of human genes linked to ageing "
           f"and one table of genes whose manipulation changed lifespan in model organisms. This page takes one gene, the "
           f"growth hormone receptor ({code(gene)}), through both tables: what GenAge states, what we store, what our engine "
           f"can and cannot answer from that, and a proposal for what a record would have to carry before a truth value "
           f"can be derived from it. It is written for the ALIS team and for the PLN team, and it can be read without the "
           f"other pages. Every figure is produced by code from the committed GenAge tables and from a recorded run of "
           f"the engine; none was typed by hand (the last section says how).", "",
           "Four terms are used throughout:", "",
           "- A **truth value** is a pair (strength, confidence). The strength says how much; the confidence says how far "
           "the strength can be trusted.",
           "- A **link** is our unit of knowledge with a truth value: `(Effect A B Sign (stv s c))`, read \"A moves B\". "
           "`Pos` means more A gives more B; `Neg` means more A gives less B.",
           "- A **route** is a chain of links from a compound to an outcome. The **ranker** scores a compound by its routes: "
           "the protective side minus the harmful side.",
           f"- A **tier** is one of our {len(tiers)} evidence categories, each with one hand-set confidence, for example "
           f"`AnimalStudies_Single` at {num(tiers['AnimalStudies_Single']['value'])}.", "",
           "**What this case shows.** A GenAge record reaches our knowledge base as plain facts with no truth value. The "
           f"human record of {code(gene)} can be given a confidence ({num(weight)}) by a table that no rule applies, and it "
           f"has no strength. The {organism} record has a direction and a size and no truth value at all. So no route "
           f"uses either, although the gene is a node the ranker already knows, because a drug acts on it.", ""]

    # ── 1 ──
    out += ["## 1. The gene and what GenAge states about it", "",
            f"**Why this gene.** {code(gene)} is record {human['GenAge ID']} of GenAge's human table and has one stated reason, "
            f"so nothing depends on a choice among reasons. It has a record in the model-organism table, the {organism} gene "
            f"{code(mouse)}, with a direction and a size. And it is a gene the ranker already holds as a node, "
            f"{code(node)}, because the growth hormone drug {compound.lower()} acts on it; so the page can show both the "
            f"atoms that exist and the route that does not.", ""]
    out += table("1.1", f"The human record, every field of the table ({code(src['human']['member'])} in {code(src['human']['archive'])}).",
                 ["Field", "Value", "What the field is"],
                 [[code(c), human[c], HUMAN_FIELDS[c]] for c in src["human"]["columns"]])
    out += [f"The field {code('why')} can hold {len(cal['table'])} different words. Here it is {code(reasons[0])}: the gene is listed because of "
            f"evidence in a mammal. The record does not say which evidence, in which animal, or in which paper. It states no "
            f"direction and no size.", ""]
    out += table("1.2", f"The model-organism record with the same symbol ({code(src['models']['member'])} in "
                        f"{code(src['models']['archive'])}).",
                 ["Field", "Value", "What the field is"],
                 [[code(c), model[c], MODEL_FIELDS[c]] for c in src["models"]["columns"]])
    out += [f"Two fields point in opposite directions, and both are right. {code('lifespan effect')} is "
            f"{code(model['lifespan effect'])}: lifespan went up in the experiment. {code('longevity influence')} is "
            f"{code(model['longevity influence'])}: the curators conclude that the gene itself works against a long life, so "
            f"the experiment must have reduced the gene's activity. The record does not say what the manipulation was "
            f"(a knockout, a knockdown, an overexpression), how many experiments or animals stand behind it, or which "
            f"paper reported it. The size is the largest change observed, not the result of one named experiment.", ""]
    several = counts["human_with_several_reasons"]
    out += table("1.3", "GenAge as a whole, in the copy we hold.",
                 ["Count", "Value"],
                 [["Human records", count(counts["human_records"])],
                  ["Human records with more than one reason", count(several)],
                  ["Human records per reason", "; ".join(f"{code(k)} {count(v)}" for k, v in counts["human_records_per_reason"].items())],
                  ["Human records whose symbol also appears in the model-organism table, letter case ignored",
                   count(counts["human_with_a_model_record_by_symbol"])],
                  ["Model-organism records", count(counts["model_records"])],
                  ["Organisms", count(len(counts["model_organisms"]))],
                  ["Model-organism records with a stated role", f"{count(counts['model_with_a_role'])} "
                   f"({count(counts['model_roles']['Pro-Longevity'])} pro-longevity, "
                   f"{count(counts['model_roles']['Anti-Longevity'])} anti-longevity)"],
                  ["Model-organism records with a size", count(counts["model_with_a_size"])],
                  ["Model-organism records with a role and a size", count(counts["model_with_a_role_and_a_size"])]])
    out += [f"The two tables do not refer to each other. {code(gene)} and {code(mouse)} meet here only because their symbols "
            f"differ by letter case, which is also how our gene lookup joins them. A shared symbol is not a statement that "
            f"two genes are the same gene in two species, and a gene whose symbol differs between species is not found "
            f"this way.", ""]

    # ── 2 ──
    out += ["## 2. What we store today", "",
            f"Two scripts turn the tables into atoms, {code(record['parsers']['human'])} and {code(record['parsers']['models'])}. "
            f"`scripts/run_etl.sh` runs them and writes their output under `build/`, a folder that is not committed. These "
            f"are all the atoms about the gene, with the line each stands on:", ""]
    out += atoms_block([(a["text"], a["file"]) for part in ("human", "models") for a in record["atoms"][part]])
    role_atom = next(a["text"] for a in record["atoms"]["models"] if a["text"].startswith("(HasLifespanEffect"))
    out += ["Three things to notice:", "",
            f"1. **No atom carries a truth value.** There is no `stv` in either block.",
            f"2. **The model-organism block keeps the role and drops the observation.** {code(role_atom)} is the curators' "
            f"reading ({code(model['longevity influence'])}). The field {code('lifespan effect')} "
            f"({code(model['lifespan effect'])}) is not written at all.",
            f"3. **One gene has three names.** The human record is {code(gene)}, the {organism} record is {code(mouse)}, and "
            f"the ranker's node is {code(node)}. No atom says that these are one gene or how they relate.", "",
            f"**How a confidence is assigned.** A human record gets a number only through this table, which maps each word "
            f"of {code('why')} to a weight:", ""]
    by_value = {}
    for name, t in tiers.items():
        by_value.setdefault(t["value"], []).append(name)
    rows = []
    for basis, entry in sorted(cal["table"].items(), key=lambda kv: (-kv[1]["value"], kv[0])):
        same = ", ".join(code(n) for n in sorted(by_value.get(entry["value"], ()))) or "none"
        rows.append([code(basis), num(entry["value"]), code(entry["file"]), same,
                     count(counts["human_records_per_reason"].get(basis, 0))])
    out += table("2.1", "The weight of each reason (`selection-basis-confidence`), and the tiers that have the same value.",
                 ["Reason", "Weight", "Where it is set", "Tier with the same value", "Human records that state it"], rows)
    note = " ".join(n["text"] for n in cal["policy_note"][1:]) if len(cal["policy_note"]) > 1 else ""
    equal = sum(1 for e in cal["table"].values() if e["value"] in by_value)
    out += [f"The weights are set by hand. The file gives no derivation. {equal} of the {len(cal['table'])} have the same "
            f"value as one of our tier constants; the file does not say whether that is intended. The comment above the table ({code(cal['policy_note'][0]['file'])}) says how several reasons combine: "
            f"\"{note}\" For {code(gene)} there is one reason, so the number is {num(weight)}. {count(several)} of the "
            f"{count(counts['human_records'])} human records have more than one reason and would take the largest weight.", "",
            f"Two limits of this number. It is a confidence with no strength, and it is attached to no statement: it "
            f"does not say what about the gene is {num(weight)} certain. And no rule applies it. We searched every `.metta` "
            f"file of the repository root: `selection-basis-confidence` is defined in `epistemic_calibration.metta` and "
            f"called nowhere, and the comment's \"use the maximum\" is not written as a rule.", ""]

    # ── 3 ──
    out += ["## 3. What is missing, shown by recorded queries", "",
            f"We added the atoms of section 2 to the ranker's knowledge base (its {len(record['stack']['files'])} files, as it "
            f"loads them) and put {len(record['queries'])} questions to the engine. The engine is PeTTa, the MeTTa runtime the "
            f"ranker runs on.", ""]
    out += table("3.1", "The questions and the engine's answers.", ["#", "Question", "Query", "Answer"],
                 [[i, q["question"], code(q["query"]), "; ".join(code(a) for a in q["answers"]) or "no answer"]
                  for i, q in enumerate(record["queries"], start=1)])
    silent = [i for i, q in enumerate(record["queries"], start=1) if not q["answers"]]
    out += ["What the engine can do with these atoms:", "",
            f"- list the gene's reasons and look up a weight for each (question 1);",
            f"- return the {organism} record's role and size as plain facts (question 2).", "",
            "What it cannot do:", "",
            f"- **Give the human gene a strength.** No field of the human record is a direction or a size.",
            f"- **Give the {organism} record a truth value.** The role and the {model['avg lifespan change (max obsv)']}% are "
            f"facts without `stv`; no rule turns them into one, as a rule does for a DrugAge row.",
            f"- **Start a link at the gene.** Questions {', '.join(str(i) for i in silent[:-1])} and {silent[-1]} have no answer: nothing with a "
            f"truth value leaves {code(gene)}, {code(mouse)} or {code(node)}.", "",
            f"**Does any route use them?** No, for three reasons that can each be checked:", "",
            f"1. The ranker's knowledge base holds no GenAge atom: "
            + ", ".join(f"{count(v)} {code(k)}" for k, v in sorted(record["stack"]["genage_atoms"].items())) + ". The files "
            "under `build/` are on no load path.",
            "2. No rule reads them. Outside their declarations, `HasSelectionBasis`, `HasLifespanEffect` and "
            "`LifespanChangePercent` appear in no `.metta` file of the repository root"
            + (f"; `InvolvesGene` appears only in {', '.join(code(n) for n in sorted({u['file'].rpartition(':')[0] for u in used.get('InvolvesGene', [])}))}, "
               f"which reads CellAge rows and is not one of the ranker's files." if used.get("InvolvesGene") else "."),
            f"3. The ranker's own run shows it (Table 3.2).", ""]
    side = item["protective"]
    route = item["routes"][0]
    request = ranker["request"]
    out += table("3.2", f"The ranker's answer today for {compound.lower()}, the drug that acts on the gene (request: "
                        f"{request['disease'].lower()}, the one disease it is a candidate for).",
                 ["Item", "Value"],
                 [["Score", num(item["score"])],
                  ["Rank", f"{item['rank']} of {count(ranker['pool']['size'])} scored candidates"],
                  ["Protective side", f"{tv(side['strength'], side['confidence'])}, from the one route "
                                      + " → ".join(code(n) for n in route["nodes"])],
                  ["Harmful side", "none"],
                  ["Links on no route", f"{code(drug['atom'])} at {code(drug['file'])}"]])
    membership = ranker["mechanism_walk"]["membership"]
    out += [f"The ranker knows that {compound.lower()} raises the activity of {code(node)}, with truth value "
            f"{tv(drug['strength'], drug['confidence'])}. The link leads nowhere: the knowledge base records that the gene "
            f"belongs to a pathway ({'; '.join(code(m['text']) for m in membership)}) and has no link with a truth value "
            f"from the gene onward. What GenAge knows about this gene and lifespan would be exactly such a link.", "",
            f"The service has one more way to answer, outside the engine: the gene lookup (`GET /genes/{gene}`) reads the "
            f"GenAge tables directly and returns {len(record['lookup']['records'])} records "
            f"({', '.join(code(s) for s in record['lookup']['sources'])}) with the fields of section 1. It returns no truth "
            f"value and takes no part in ranking.", ""]

    # ── 4 ──
    out += ["## 4. A proposal: what a GenAge record should carry", "",
            "*This section is a proposal for Igor and Hedra to review. It changes no file: nothing below is stored, and "
            "the ranker's numbers are as in section 3.*", "",
            "A truth value can be derived from a record only if the record states an observation: what was done, to which "
            "gene, in which animal, what happened to lifespan and by how much, and where that was reported. Table 4.1 lists "
            f"the fields and what the export gives for {code(mouse)} today.", ""]
    change = model["avg lifespan change (max obsv)"]
    half = f"{lift['half_saturation']:g}"
    fields = [
        ["Organism and the gene's own id", "the evidence category depends on the animal", "yes",
         f"{model['organism']}, Entrez {model['entrez gene id']}, {code(mouse)}"],
        ["The human gene it corresponds to, and the source of that mapping", "joins the record to the human gene and to "
         "the ranker's node without relying on the symbol", "no", "not in the export"],
        ["One record per experiment", "each experiment is one observation; today a row is one gene in one organism", "no",
         "one row for the gene"],
        ["Kind of intervention (knockout, knockdown, overexpression, mutation)", "with the direction, it gives the sign of "
         "the gene's effect", "no", "not in the export"],
        ["Direction of the lifespan change", "the observation itself", f"yes, as {code('lifespan effect')}; our parser does not "
         f"write it", model["lifespan effect"]],
        ["Size of the change, and whether it is of mean or of median lifespan", "the strength", "in part: the largest "
         "change observed", f"{change}%"],
        ["Significance or p-value", "scales the confidence, as for a DrugAge row", "no", "not in the export"],
        ["Animals in the treated and in the control group, sex, strain", "a count-based confidence needs a count", "no",
         "not in the export"],
        ["Paper (PubMed id)", "the unit of independent evidence; lets the same paper be counted once across databases", "no",
         "not in the export"],
        ["The gene's role (pro- or anti-longevity)", "today the only stored field; it should follow from the two fields "
         "above and be kept as a check", f"yes, as {code('longevity influence')}", model["longevity influence"]],
    ]
    out += table("4.1", f"Proposed fields of a model-organism record, and the {code(mouse)} record today.",
                 ["Field", "What it is needed for", "In the export today", f"Value for {code(mouse)}"], fields)
    out += [f"For a human record the proposal is one more field: **for each reason, the evidence it rests on**. For "
            f"{code('mammal')} and {code('model')} that is the model-organism records; for {code('human')} and "
            f"{code('human_link')} a human study with its effect and paper; for {code('cell')} a cell experiment; for "
            f"{code('functional')}, {code('upstream')} and {code('downstream')} the partner gene. With that field the human "
            f"record of {code(gene)} would point at the {code(mouse)} record, and its truth value would be derived from that "
            f"record by the step from animals to humans, not read from the table of section 2. Otherwise the same "
            f"{organism} evidence would be counted twice: once as the {organism} record and once as the {num(weight)} of the "
            f"human record.", "",
            "**From a record to a link.** The proposal reuses the rule our DrugAge rows already go through, so that a gene "
            "experiment and a compound experiment in the same animal are valued alike:", "",
            f"- **Sign** from the role: {code('Anti-Longevity')} gives `Neg` (more of the gene's activity, less lifespan), "
            f"{code('Pro-Longevity')} gives `Pos`.",
            f"- **Strength** = |Δ| / (|Δ| + {half}), where Δ is the change of lifespan in percent: "
            f"{change} / ({change} + {half}) = {num(lift['strength'])}.",
            f"- **Confidence** = the tier of the animal × the significance gate: {code(lift['tier'])} "
            f"({num(lift['tier_confidence'])}) for a vertebrate, × {num(lift['gate'])} because significance is not reported "
            f"= {num(lift['confidence'])}.", "",
            "The link this gives, shown here and stored nowhere:", ""]
    link_text = f"(Effect {g1['from']} {g1['to']} {g1['sign']} (stv {num(g1['strength'])} {num(g1['confidence'])}))"
    out += atoms_block([(link_text, None)])
    out += table("4.2", "The constants the proposal uses. All exist today; the proposal introduces no new number, and three choices.",
                 ["Constant or choice", "Value", "Status"],
                 [["Half-saturation of the lifespan change", f"{half}%", "existing, the DrugAge rule"],
                  [f"Tier of a vertebrate experiment, {code(lift['tier'])}", num(lift["tier_confidence"]), "existing"],
                  ["Significance gate for an unreported significance", num(lift["gate"]), "existing, the DrugAge rule"],
                  [f"Step from animals to humans, {code(m2['from'])} → {code(m2['to'])}", tv(m2["strength"], m2["confidence"]),
                   "existing, as the ranker applies it to rapamycin"],
                  [f"Definition, {code(m3['from'])} → {code(m3['to'])}", tv(m3["strength"], m3["confidence"]), "existing"],
                  ["The record counts as one experiment of unreported significance", "no number", "**introduced by this proposal**"],
                  ["The largest change observed stands for the size", "no number", "**introduced by this proposal**; it overstates "
                   "the typical result"],
                  ["One record is one observation in a count-based reading", "n = 1", "**introduced by this proposal**"]])

    out += ["**The truth value under each rule set.** We can value a chain of links in five ways. `legacy` is what the "
            "ranker uses today: strengths multiply, confidences multiply, and each link after the first costs "
            f"{num(constants['hop_discount'])} of the confidence. `libpln` is the PLN library's Modus Ponens applied link by "
            "link. `uptake_v1` is the deduction policy of Khellar Crawford's \"Confidence at Uptake\" draft, which gives a "
            "range of strengths when a rule does not say what holds without its premise. `beta_variance` is a Python port "
            "of Roman Treutlein's formulas in PeTTaChainer, in which a confidence c stands for a count n = c·k / (1 − c); it "
            f"is shown at k = {K_VALUES[0]}, the chainer's default, and at k = {K_VALUES[1]}.", "",
            f"The chain is the proposed link, called G1, then the two links the ranker already applies to animal lifespan "
            f"evidence: M2, the step from animals to humans, and M3, the definition that a longer life is lower mortality. "
            f"Its sign is `{prop['gene_sign']}`: more activity of the gene, more mortality.", ""]
    valued = [p.route(_tvs(prop["gene_chain"])) for p in pols]
    out += table("4.3", f"What the {code(mouse)} record would say about {code(gene)} and human mortality under each rule set: "
                        f"(strength, confidence), or a strength range and a confidence.",
                 ["Rule set", f"G1: {code(g1['from'])} → {code(g1['to'])}", f"After M2: → {code(m2['to'])}",
                  f"After M3: → {code(m3['to'])}", "s × c"],
                 [[policy_name(p), *[_step_cell(s) for s in v.steps], num(v.value)] for p, v in zip(pols, valued)])
    beta = [v for p, v in zip(pols, valued) if p.name == "beta_variance"]
    out += [f"Today's answer to the same question is no strength and a confidence of {num(weight)} that no rule reads. The "
            f"spread of the table is the point for the PLN team: the conclusion's confidence is {num(valued[0].confidence)} "
            f"under our rule, {num(beta[0].confidence)} under `beta_variance` at k = {K_VALUES[0]} and "
            f"{num(beta[1].confidence)} at k = {K_VALUES[1]}, from the same record.", ""]
    as_counts = [("G1 as derived above", g1["confidence"]), (f"The human record's weight today ({code(reasons[0])})", weight)]
    out += table("4.4", "The same confidences read as counts, n = c·k / (1 − c), and one record read as one observation, c = n / (n + k).",
                 ["Truth value", "Confidence"] + [f"Count at k = {k}" for k in K_VALUES],
                 [[name, num(c), *[count(round(tvp.confidence_to_count(c, float(k)), 2)) for k in K_VALUES]] for name, c in as_counts]
                 + [["One record as one observation (n = 1)", "by k",
                     *[f"c = {num(tvp.count_to_confidence(1.0, float(k)))}" for k in K_VALUES]]])

    out += [f"**What the link would let the ranker do.** With G1 stored, {compound.lower()} would have a second route: "
            + " → ".join(code(n) for n in [drug["from"], drug["to"], g1["to"], m2["to"], m3["to"]])
            + f". Its sign is `{prop['drug_sign']}`: the drug raises the activity of a gene whose activity shortens life in "
            f"the {organism}, so the route points against the drug. Today the drug's harmful side is empty.", ""]
    dvalued = [p.route(_tvs(prop["drug_chain"])) for p in pols]
    out += table("4.5", f"The route against {compound.lower()} under each rule set. An illustration: no file holds G1.",
                 ["Rule set", "The route's conclusion", "s × c"],
                 [[policy_name(p), _step_cell(v.steps[-1]), num(v.value)] for p, v in zip(pols, dvalued)])
    out += [f"Two cautions. A route that ends at mortality enters a disease's score only when the request's risk profile "
            f"names that disease as a cause of death, which the request of Table 3.2 does not; so even stored, this route "
            f"would be reported and not scored there. And the route rests on one {organism} record whose experiment we cannot "
            f"name, so it is a reason to look, not a finding about the drug.", ""]

    # ── 5 ──
    out += ["## 5. Open questions", "",
            "For the PLN team:", "",
            f"1. **What is the statement?** \"{code(gene)} is an ageing gene\" has no direction. Should a gene record become a "
            f"link from the gene's activity to lifespan, as G1 does, or a membership in a class of ageing genes with a "
            f"truth value of its own?",
            f"2. **What is one observation?** The export has one row per gene and organism. Is n one record, one paper, one "
            f"experiment or one animal? Table 4.4 shows that the answer, with k, sets the confidence anywhere between "
            f"{num(tvp.count_to_confidence(1.0, float(K_VALUES[0])))} and {num(tvp.count_to_confidence(1.0, float(K_VALUES[1])))} "
            f"for a single record.",
            "3. **A strength from a lifespan change.** We reuse a saturating function of the percent change. The chainer "
            "reads a strength as a probability. Which probability should a knockout experiment state?",
            f"4. **Reasons that are not observations.** {code('functional')}, {code('upstream')}, {code('downstream')} and "
            f"{code('putative')} say that a gene is related to another gene. Should they be rules from that gene's link, with "
            f"their own truth value, and never a confidence of the gene itself?",
            f"5. **Several reasons.** Our table takes the largest weight. If each reason pointed at its own evidence, would "
            f"revision over the reasons be right, and when are two reasons the same evidence?",
            "6. **The step between species.** One rule carries any animal result to humans at strength "
            f"{num(m2['strength'])} and confidence {num(m2['confidence'])}. Should a gene with a known human counterpart "
            f"be carried by a rule about that pair of genes?", "",
            "For ALIS:", "",
            "1. **Which GenAge fields does ALIS hold?** The export we use has no manipulation, no paper and no per-experiment "
            "result. Does the full GenAge entry of a gene carry the observations and references that the export lacks, and "
            "can ALIS supply them?",
            f"2. **Gene identity.** Which identifier should join a human gene, its counterpart in another species and a "
            f"drug target: Entrez, Ensembl, UniProt? Today the join is the symbol, and {count(counts['human_with_a_model_record_by_symbol'])} "
            f"of {count(counts['human_records'])} human records find a model-organism record that way.",
            f"3. **Is a route against a drug wanted?** Table 4.5 would put growth hormone on the harmful side from "
            f"{organism} genetics. Should evidence of this kind reach a clinician, and with what wording?",
            "4. **Which statement should a gene record support in ALIS?** A link to lifespan, as here, or links to the "
            "diseases and biomarkers a clinician asks about?", ""]

    # ── how ──
    engine = ranker["engine"]
    out += ["## How this page was made", "",
            f"- `python -m scripts.atlas.examples.record_genage` wrote [`recorded/genage.json`](recorded/genage.json): the "
            f"records read from the committed archives, the atoms the two parsers write for them (run into a temporary "
            f"folder, as `scripts/run_etl.sh` runs them into `build/`), the table of weights with file and line, the "
            f"search of the `.metta` files, the {len(record['queries'])} queries run on PeTTa, and the ranker's run for {compound.lower()} "
            f"(knowledge base version `{engine['kb_version'][:12]}`, engine {engine['runtime']}, rule set "
            f"`{engine['chain_confidence']}`).",
            "- The proposed link is computed by the DrugAge row rule itself (`ontology.drugage_fold.lift_row`), not restated.",
            "- M2 and M3 are read from the recorded rapamycin run ([`recorded/rapamycin.json`](recorded/rapamycin.json)).",
            "- Tables 4.3, 4.4 and 4.5 are computed by `pln_chat/core/tv_policy.py`; nothing in them is typed.",
            "- `python -m scripts.atlas.examples.build` writes this page; `tests/test_pln_examples.py` checks every table "
            "against the values it was generated from.", ""]
    return "\n".join(out)

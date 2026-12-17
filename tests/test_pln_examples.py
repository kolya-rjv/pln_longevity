"""The worked-example pages of docs/pln_examples (scripts/atlas/examples/).

What is pinned:

* the pages, the index and the chainer case files regenerate byte for byte from the committed records, twice;
* every table of a page equals the values it was generated from, recomputed here without the page builder: the stored
  atoms and the recorded routes, the reasoning trace against lib_pln's formulas, `core.tv_policy` for the rule sets,
  `ontology.drugage_fold` for the fold, the study records for sizes and counts, and the chainer's saved answer files read
  line by line;
* the rosuvastatin page reproduces the reference figures of the route (0.5, 0.70), (0.5, 0.75): legacy (0.25, 0.4725),
  libpln (0.26, 0.525), uptake_v1 0.25 to 0.75 at 0.525, beta_variance (0.50, 0.0135) at k = 800 and (0.50, 0.8104) at k = 1;
* the chainer's saved answers on plain chains equal the `beta_variance` port, and every question in a case file has one
  answer at each k;
* no count the abstracts do not state appears on a page;
* the rosuvastatin page's statements about the case as a whole (one link decides, one evidence unit, no mechanism route in
  the pool) and about the chainer counting the same pair of rules in both branches of a condition, each against the
  recorded run and the saved proof term;
* the resveratrol page reproduces the figures of the database document (170 rows, 37 papers, 12 species; the two sides
  and the net +0.1363; -0.0460 and +0.0321 under the other two conventions for a row of no change; mice only (0.0652,
  0.8526), +0.0556, `no_effect`), and its tables equal the DrugAge row rule, revision and `core.tv_policy` redone here
  from the recorded rows, and the chainer's saved answers;
* the GenAge page: its record tables against the committed archives read here, its atoms against what the two parsers
  write, its weights against the calibration file, its proposal against the DrugAge row rule and `core.tv_policy`;
* with PeTTa: the committed records are what the ranker returns today.

    pytest tests/test_pln_examples.py -q
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
for _p in (str(REPO), str(REPO / "pln_chat")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.atlas.examples import build, chainer  # noqa: E402
from scripts.atlas.examples.common import (CASES, CHAINER_CASES, CHAINER_OUTPUT, DRUGAGE_BUILD, GENAGE, GENAGE_RECORD,  # noqa: E402
                                           K_VALUES, PAGES_DIR, RECORDED_DIR, load_json, read_atom, stv_of, tokens)
from core import tv_policy as tvp  # noqa: E402
from core.metta_runtime import PettaRuntime  # noqa: E402
from ontology import drugage_fold as df  # noqa: E402

POLICY_COLUMNS = ["legacy", "libpln", "uptake_v1", "beta_variance(k=800)", "beta_variance(k=1)"]


def _real_petta_available() -> bool:
    try:
        return PettaRuntime().available() and PettaRuntime().run_program("", ["!(+ 1 2)"]) == [["3"]]
    except Exception:
        return False


REAL_PETTA = _real_petta_available()
requires_petta = pytest.mark.skipif(not REAL_PETTA, reason="PeTTa is not installed here (bash scripts/setup_petta.sh)")


# ── reading a page ──────────────────────────────────────────────────────────────

def _tables(text: str) -> dict:
    """{table number: (caption, header cells, rows of cells)} of a page."""
    out, lines, i = {}, text.split("\n"), 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("**Table "):
            number = line[len("**Table "):].split(".**", 1)[0]
            caption = line.split(".**", 1)[1].strip()
            j = i + 1
            while not lines[j].startswith("|"):
                j += 1
            grid = []
            while j < len(lines) and lines[j].startswith("|"):
                grid.append([c.strip() for c in lines[j].strip().strip("|").split(" | ")])
                j += 1
            out[number] = (caption, [c.strip() for c in lines[i + 2].strip().strip("|").split("|")], grid[2:])
            i = j
        else:
            i += 1
    return out


def _pairs(cell: str) -> list:
    """Every "(a, b)" of two numbers in a cell, in order. `(State X)` and the like are not numbers and are passed over."""
    found, i = [], 0
    while True:
        i = cell.find("(", i)
        if i < 0:
            return found
        j = cell.find(")", i)
        parts = cell[i + 1:j].split(", ") if j > 0 else []
        if len(parts) == 2:
            try:
                found.append((float(parts[0]), float(parts[1])))
            except ValueError:
                pass
        i += 1


def _ticks(text: str) -> list:
    """The `code` spans of a line."""
    return text.split("`")[1::2]


def _near(shown: float, value: float, places: int = 4) -> bool:
    return abs(shown - value) <= 0.5 * 10 ** -places + 1e-12


def _same_tv(shown: tuple, value: tuple, places: int = 4) -> bool:
    return _near(shown[0], value[0], places) and _near(shown[1], value[1], places)


def _number(cell: str) -> float:
    return float(cell.replace(",", "").replace("%", "").split()[0])


@pytest.fixture(scope="module")
def pages() -> dict:
    return {name: (PAGES_DIR / f"{name}.md").read_text(encoding="utf-8") for name in ("rosuvastatin", "rapamycin")}


@pytest.fixture(scope="module")
def records() -> dict:
    return {name: load_json(RECORDED_DIR / f"{name}.json") for name in CASES}


@pytest.fixture(scope="module")
def inputs() -> build.Inputs:
    return build.Inputs()


def _saved(k: int) -> dict:
    """{(case, label): (strength, confidence)} read from the chainer's answer file, without the page builder's reader: the
    truth value is the last `(STV s c)` of an answer line."""
    out = {}
    for line in (CHAINER_OUTPUT / f"k{k}.txt").read_text(encoding="utf-8").splitlines():
        if not line.startswith("(ANS ") or "(STV " not in line:
            continue
        words = line.split()
        s, c = line[line.rfind("(STV ") + 5:].split(")")[0].split()
        out.setdefault((words[1], words[2]), []).append((float(s), float(c)))
    return out


def _policies(constants: dict) -> dict:
    return {"legacy": tvp.get_policy("legacy", hop_discount=constants["hop_discount"]),
            "libpln": tvp.get_policy("libpln", leak=constants["leak"]), "uptake_v1": tvp.get_policy("uptake_v1"),
            **{f"beta_variance(k={k})": tvp.get_policy("beta_variance", k=float(k)) for k in K_VALUES}}


def _shown_valuation(cell: str):
    """A page's rule-set cell as ((s, c), None) or ((low, c), (low, high))."""
    if " to " in cell:
        rng, c = cell.split(", ")
        lo, hi = rng.split(" to ")
        return (float(lo), float(c)), (float(lo), float(hi))
    return _pairs(cell)[0], None


def _check_valuation(cell: str, v) -> None:
    shown, rng = _shown_valuation(cell)
    assert _same_tv(shown, (v.strength, v.confidence)), (cell, v)
    if v.strength_range is not None and v.strength_range[0] != v.strength_range[1]:
        assert rng is not None and _near(rng[1], v.strength_range[1]), (cell, v.strength_range)
    else:
        assert rng is None, cell


def _engine_route(links: list, leak: float, discount: float) -> dict:
    """What core/pln_chainer.py does with a route, from lib_pln's formulas alone: `links` is [(sign, s, c), ...]."""
    taken, not_taken = (1.0, 1.0), (0.0, 1.0)
    applications = []
    for sign, s, c in links:
        implication = (leak + (1.0 - leak) * s, c)
        a, b = tvp.libpln_modus_ponens(taken, implication, leak), tvp.libpln_modus_ponens(not_taken, implication, leak)
        applications.append(("Modus Ponens", [taken, not_taken, implication, a, b]))
        if sign == "Neg":
            na, nb = (1.0 - a[0], a[1]), (1.0 - b[0], b[1])
            applications.append(("Negation elimination", [a, b, na, nb]))
            a, b = na, nb
        taken, not_taken = a, b
    hops = len(links)
    return {"applications": applications, "taken": taken[0], "not_taken": not_taken[0], "divisor": (1.0 - leak) ** hops,
            "strength": abs(taken[0] - not_taken[0]) / (1.0 - leak) ** hops, "library_confidence": taken[1],
            "factor": discount ** (hops - 1), "confidence": taken[1] * discount ** (hops - 1)}


def _check_rule_table(table: tuple, route: dict, constants: dict) -> dict:
    links = [(e["sign"], e["strength"], e["confidence"]) for e in route["evidence"]]
    engine = _engine_route(links, constants["leak"], constants["hop_discount"])
    rows = table[2]
    assert len(rows) == len(engine["applications"])
    for row, (rule, values) in zip(rows, engine["applications"]):
        assert row[1] == rule
        shown = _pairs(row[2]) + _pairs(row[3]) + _pairs(row[4])
        assert len(shown) == len(values), row
        for got, want in zip(shown, values):
            assert _same_tv(got, want), (row, got, want)
    assert math.isclose(engine["strength"], route["strength"], abs_tol=1e-12)
    assert math.isclose(engine["confidence"], route["confidence"], abs_tol=1e-12)
    return engine


def _check_readout(row: list, engine: dict) -> None:
    want = [engine["taken"], engine["not_taken"], engine["divisor"], engine["strength"], engine["library_confidence"],
            engine["factor"], engine["confidence"]]
    for cell, value in zip(row[1:], want):
        assert _near(float(cell), value), (row, value)


# ── regeneration ────────────────────────────────────────────────────────────────

def test_the_pages_the_index_and_the_case_files_regenerate_byte_for_byte():
    first, second = build.build(), build.build()
    assert first == second
    names = {p.relative_to(PAGES_DIR).as_posix() for p in first}
    assert names == {"README.md", "rosuvastatin.md", "rapamycin.md", "resveratrol.md", "genage.md",
                     "chainer/cases/rosuvastatin.metta", "chainer/cases/rapamycin.metta", "chainer/cases/resveratrol.metta"}
    for path, text in first.items():
        assert path.read_bytes() == text.encode("utf-8"), f"{path.name} on disk is not what the builder writes"
    assert build.main(["--check"]) == 0


def test_each_page_has_the_seven_parts_in_order(pages):
    for name, text in pages.items():
        heads = [line for line in text.split("\n") if line.startswith("## ")]
        assert [h[3:5] for h in heads[:7]] == [f"{i}." for i in range(1, 8)], (name, heads)
        assert "question" in heads[0].lower() and "starting links" in heads[1].lower()
        assert "rule application" in heads[2].lower() and "rule set" in heads[3].lower()
        assert "PeTTaChainer" in heads[4] and "study size" in heads[5].lower() and "questions" in heads[6].lower()


# ── rosuvastatin ────────────────────────────────────────────────────────────────

def _routes_by_label(page_tables: dict, record: dict) -> dict:
    """{"R1": route, ...} from the captions of the rule tables, which name each route's nodes."""
    out = {}
    for number, (caption, _, _) in page_tables.items():
        if number.startswith("3.") and caption.startswith("Route R"):
            label = caption.split(":")[0].split()[1]
            nodes = _ticks(caption.split("(links")[0])
            out[label] = next(r for r in record["item"]["routes"] if r["nodes"] == nodes)
    return out


def test_rosuvastatin_answer_and_links_equal_the_record_and_the_stored_atoms(pages, records):
    text, record = pages["rosuvastatin"], records["rosuvastatin"]
    tables, item = _tables(text), records["rosuvastatin"]["item"]
    answer = dict((row[0], row[1]) for row in tables["1.1"][2])
    assert _near(float(answer["Score"]), item["score"])
    assert answer["Rank"].startswith(f"{item['rank']} of {record['pool']['size']} ")
    assert _same_tv(_pairs(answer["Protective side"])[0], (item["protective"]["strength"], item["protective"]["confidence"]))
    assert item["harmful"] is None and answer["Harmful side"] == "none"

    stored = dict(record["links"])
    stored.update({f"{l['from']}>{l['to']}": l for l in record["mechanism_walk"]["links"]})
    rows = tables["2.1"][2]
    assert len(rows) == len(stored)
    for row in rows:
        frm, to = _ticks(row[1])
        atom = read_atom(stored[f"{frm}>{to}"]["atom"])
        s, c = stv_of(atom)
        assert _ticks(row[2]) == [atom[3]]
        assert _same_tv(_pairs(row[3])[0], (s, c)), row
        tier = _ticks(row[5])[0]
        assert record["constants"]["tiers"][tier]["value"] == c and _near(float(row[5].split()[-1]), c)
        source = read_atom(stored[f"{frm}>{to}"]["source"][0])
        assert source[5] == tier
        ids = [read_atom(e["text"])[3].strip('"') for e in stored[f"{frm}>{to}"]["evidence_ids"]]
        assert set(_ticks(row[6])) == set(ids)
    for row in tables["2.2"][2]:
        assert _near(float(row[1]), record["constants"]["tiers"][_ticks(row[0])[0]]["value"])


def test_the_trial_link_strength_is_the_ratio_rule_on_the_study_records_hazard_ratio(pages, records, inputs):
    record = records["rosuvastatin"]
    half = record["constants"]["outcome_ratio_half_saturation"]["value"]
    study = inputs.study("18997196")
    primary = next(o for o in study["read"]["outcomes"] if o["role"] == "primary")
    ratio = primary["effect"]["value"]
    x = abs(math.log(ratio))
    s, c = stv_of(read_atom(record["links"]["Rosuvastatin>CardiovascularDisease"]["atom"]))
    assert abs(x / (x + half) - s) < 5e-7
    line = next(l for l in pages["rosuvastatin"].split("\n") if l.startswith("- *Strength*: the outcome-ratio rule"))
    assert f"is {ratio:g}," in line and f"= {x:.4f} and" in line and f"+ {half:.4f}) = {s:.4f}." in line
    assert f"h = {half:.4f}" in pages["rosuvastatin"]


def test_rosuvastatin_rule_applications_equal_the_library_formulas_and_the_trace(pages, records):
    record = records["rosuvastatin"]
    tables = _tables(pages["rosuvastatin"])
    routes = _routes_by_label(tables, record)
    assert len(routes) == len(record["item"]["routes"]) == 4
    readouts = {row[0]: row for row in tables["3.5"][2]}
    applications = 0
    for number, (caption, _, _) in tables.items():
        if not (number.startswith("3.") and caption.startswith("Route R")):
            continue
        label = caption.split(":")[0].split()[1]
        engine = _check_rule_table(tables[number], routes[label], record["constants"])
        _check_readout(readouts[label], engine)
        applications += len(engine["applications"])
        traced = next(c for c in record["item"]["trace"]["conclusions"] if c["path"] == routes[label]["nodes"])
        assert math.isclose(traced["readout"]["level1"], engine["taken"], abs_tol=1e-12)
        assert math.isclose(traced["readout"]["level0"], engine["not_taken"], abs_tol=1e-12)
    check = record["item"]["trace"]["check"]
    assert applications == check["applications"] == check["reproduced"] and check["mismatched"] == 0
    assert f"holds {applications} rule applications" in pages["rosuvastatin"]


def test_rosuvastatin_combination_and_the_what_if_revision(pages, records):
    record = records["rosuvastatin"]
    tables = _tables(pages["rosuvastatin"])
    routes = _routes_by_label(tables, record)
    policies = _policies(record["constants"])
    kept = []
    for row in tables["3.6"][2]:
        route = routes[row[0]]
        assert _same_tv(_pairs(row[2])[0], (route["strength"], route["confidence"]))
        assert _near(float(row[3]), route["strength"] * route["confidence"])
        assert [int(u) for u in row[4].split(", ")] == sorted(route["units"])
        if row[5].startswith("kept"):
            kept.append(row[0])
    # the routes share a unit, so none is revised; the best stands and is the protective side
    assert len(set.intersection(*[set(r["units"]) for r in routes.values()])) == 1
    best = max(routes, key=lambda l: routes[l]["strength"] * routes[l]["confidence"])
    assert kept == [best] and [l for l, r in routes.items() if r["combined"]] == [best]
    side = record["item"]["protective"]
    assert side["read_out"] == "best_route" and side["best_route"]["nodes"] == routes[best]["nodes"]
    assert math.isclose(record["item"]["score"], routes[best]["strength"] * routes[best]["confidence"], abs_tol=1e-12)

    caption, header, rows = tables["3.7"]
    a_label, b_label = header[1], header[2]
    assert a_label == best
    for row, label in zip(rows, POLICY_COLUMNS):
        policy = policies[label]
        a = policy.route([(e["strength"], e["confidence"]) for e in routes[a_label]["evidence"]])
        b = policy.route([(e["strength"], e["confidence"]) for e in routes[b_label]["evidence"]])
        merged = policy.combine([a, b])
        _check_valuation(row[1], a)
        _check_valuation(row[2], b)
        _check_valuation(row[3], merged)
        assert _near(float(row[4]), merged.value) and _near(float(row[5]), a.value)
        assert merged.value < a.value          # what the sentence under the table says


def test_rosuvastatin_page_reproduces_the_reference_figures(pages, records):
    record = records["rosuvastatin"]
    tables = _tables(pages["rosuvastatin"])
    routes = _routes_by_label(tables, record)
    label = next(l for l, r in routes.items() if r["nodes"] == ["Rosuvastatin", "Biomarker_LDLCholesterol", "CoronaryHeartDisease"])
    assert [(e["strength"], e["confidence"]) for e in routes[label]["evidence"]] == [(0.5, 0.7), (0.5, 0.75)]
    header, rows = tables["4.1"][1], tables["4.1"][2]
    row = next(r for r in rows if r[0].startswith(label + " "))
    shown = dict(zip([h.replace("`", "") for h in header[1:]], row[1:]))
    assert shown == {"legacy": "(0.25, 0.4725)", "libpln": "(0.26, 0.525)", "uptake_v1": "0.25 to 0.75, 0.525",
                     "beta_variance, k = 800": "(0.50, 0.0135)", "beta_variance, k = 1": "(0.50, 0.8104)"}
    # and they are tv_policy's own values for that route
    compared = tvp.compare([(0.5, 0.70), (0.5, 0.75)])
    assert list(compared) == POLICY_COLUMNS
    for cell, v in zip(row[1:], compared.values()):
        _check_valuation(cell, v)


def test_rosuvastatin_rule_set_tables_equal_tv_policy(pages, records):
    record = records["rosuvastatin"]
    tables = _tables(pages["rosuvastatin"])
    routes = _routes_by_label(tables, record)
    policies = _policies(record["constants"])
    rows = tables["4.1"][2]
    assert len(rows) == len(routes) + 1
    for row in rows[:-1]:
        route = routes[row[0].split()[0]]
        links = [(e["strength"], e["confidence"]) for e in route["evidence"]]
        for cell, label in zip(row[1:], POLICY_COLUMNS):
            _check_valuation(cell, policies[label].route(links))
        assert _same_tv(_pairs(row[1])[0], (route["strength"], route["confidence"]))     # legacy is the ranker's own value
    walk = [(l["strength"], l["confidence"]) for l in record["mechanism_walk"]["links"]]
    assert "no route" in rows[-1][0] and len(walk) == 2
    for cell, label in zip(rows[-1][1:], POLICY_COLUMNS):
        _check_valuation(cell, policies[label].route(walk))

    figure = next(r for r in routes.values() if r["nodes"][-1] == "CoronaryHeartDisease" and r["hops"] == 2)
    links = [(e["strength"], e["confidence"]) for e in figure["evidence"]]
    steps = [(k, s) for k in K_VALUES for s in tvp.value_route(links, "beta_variance", k=float(k)).steps]
    assert len(tables["4.2"][2]) == len(steps)
    for row, (k, step) in zip(tables["4.2"][2], steps):
        assert int(row[0]) == k
        assert _same_tv(_pairs(row[2])[0], tuple(step["antecedent"])) and _same_tv(_pairs(row[3])[0], tuple(step["link"]))
        assert _pairs(row[4])[0] == (0.5, 0.0)
        variances = [float(x) for x in row[5].split(", ")]
        for got, key in zip(variances, ("with", "without", "antecedent")):
            assert _near(got, step["variances"][key], 6)
        assert _near(float(row[6]), step["variance"], 6)
        assert _same_tv(_pairs(row[7])[0], (step["strength"], step["confidence"]))
        assert _near(_number(row[8]), tvp.confidence_to_count(step["confidence"], float(k)), 2)

    ranks = {p["policy"]: p for p in record["policy_ranks"]}
    assert list(ranks) == POLICY_COLUMNS
    for row, label in zip(tables["4.3"][2], POLICY_COLUMNS):
        p = ranks[label]
        assert _near(float(row[1]), p["score"]) and int(row[2]) == p["rank"] and row[3] == p["first"]
        assert _near(float(row[4]), p["kendall_tau"])


def test_rosuvastatin_chainer_table_equals_the_saved_answers(pages, records):
    record = records["rosuvastatin"]
    tables = _tables(pages["rosuvastatin"])
    saved = {k: _saved(k) for k in K_VALUES}
    rows = tables["5.1"][2]
    assert {_ticks(r[0])[0] for r in rows} == {"rosuTrial", "rosuLdl", "rosuHmgcr", "rosuTrialAndRoute",
                                               "rosuTrialAndApproval", "rosuAll"}
    for row in rows:
        key = (_ticks(row[0])[0], _ticks(row[2])[0])
        for cell, k in zip(row[4:6], K_VALUES):
            answers = saved[k][key]
            assert len(answers) == 1 and _same_tv(_pairs(cell)[0], answers[0]), (row, k)
    # on plain chains the chainer is the beta_variance port
    routes = {tuple(r["nodes"]): r for r in record["item"]["routes"]}
    ldl = [(e["strength"], e["confidence"]) for e in routes[("Rosuvastatin", "Biomarker_LDLCholesterol", "CoronaryHeartDisease")]["evidence"]]
    walk = [(l["strength"], l["confidence"]) for l in record["mechanism_walk"]["links"]]
    for k in K_VALUES:
        for key, links in ((("rosuLdl", "CardiovascularDiseaseLowered"), ldl), (("rosuHmgcr", "LipidMetabolismLowered"), walk)):
            got, want = saved[k][key][0], tvp.value_route(links, "beta_variance", k=float(k))
            assert math.isclose(got[0], want.strength, abs_tol=1e-9) and math.isclose(got[1], want.confidence, abs_tol=1e-9)


def test_rosuvastatin_size_tables_equal_the_study_records(pages, records, inputs):
    text, record = pages["rosuvastatin"], records["rosuvastatin"]
    tables = _tables(text)
    for row in tables["6.1"][2]:
        pmid = row[1].split("PMID ")[1]
        people = (inputs.study(pmid)["read"].get("participants") or {}).get("value")
        if people is None:
            assert row[2] == "not stated in the abstract" and row[4] == row[5] == ""
            continue
        assert _number(row[2]) == people
        for cell, k in zip(row[4:6], K_VALUES):
            assert _near(float(cell), people / (people + k), 6)
    for row in tables["6.2"][2]:
        c = record["constants"]["tiers"][_ticks(row[0])[0]]["value"]
        assert _near(float(row[1]), c)
        for cell, k in zip(row[2:4], K_VALUES):
            assert _near(_number(cell), c * k / (1 - c), 2)

    study = inputs.study(CASES["rosuvastatin"]["count_illustration"])
    arms = study["read"]["arms"]
    primary = next(o for o in study["read"]["outcomes"] if o["role"] == "primary")
    by_role = {arms[p["arm"]]["role"]: (p["events"], arms[p["arm"]]["n"]) for p in primary["per_arm"]}
    saved = {k: _saved(k) for k in K_VALUES}
    for row, role, case in zip(tables["6.3"][2], ("intervention", "control"), ("twoArm", "twoArmControl")):
        events, n = by_role[role]
        shown_events, shown_n = (_number(x) for x in row[1].split(" / "))
        assert (shown_events, shown_n) == (events, n)
        assert _near(float(row[2]), events / n)
        for cell, k in zip(row[3:5], K_VALUES):
            assert _near(float(cell), tvp.count_to_confidence(n, float(k)), 6)
            got = saved[k][(case, "PrimaryEvent")][0]
            assert math.isclose(got[0], events / n, abs_tol=1e-12)
            assert math.isclose(got[1], tvp.count_to_confidence(n, float(k)), abs_tol=1e-12)


def test_no_count_the_abstracts_do_not_state_is_on_a_page(pages, inputs):
    """JUPITER's abstract gives rates only, and ASCOT-LLA's gives events without group sizes. The per-group figures that
    circulate for JUPITER (and that the spike's case 3 used from memory) must not appear."""
    jupiter = inputs.study("18997196")
    assert all("events" not in p for o in jupiter["read"]["outcomes"] for p in o.get("per_arm", ()))
    assert all("n" not in a for a in jupiter["read"]["arms"])
    assert all("n" not in a for a in inputs.study(CASES["rosuvastatin"]["events_only"])["read"]["arms"])
    # the only two-sided rule with counts, on the page and in the case file, is the study whose abstract states them
    illustration = inputs.two_arm(CASES["rosuvastatin"]["count_illustration"])
    table = _tables(pages["rosuvastatin"])["6.3"]
    assert illustration["study"] in table[0] and len(table[2]) == 2
    case = (CHAINER_CASES / "rosuvastatin.metta").read_text(encoding="utf-8")
    stated = {f"(/ {float(illustration[side]['events'])!r} {float(illustration[side]['n'])!r})" for side in ("with", "without")}
    divisions = [line[i:line.index(")", i) + 1] for line in case.splitlines() if not line.startswith(";")
                 for i in range(len(line)) if line.startswith("(/ ", i)]
    assert divisions and set(divisions) == stated
    assert "(/ " not in (CHAINER_CASES / "rapamycin.metta").read_text(encoding="utf-8")
    assert "The counts are therefore not shown here." in pages["rosuvastatin"]


def test_rosuvastatin_statements_about_the_case_and_the_double_counting(pages, records):
    text, record, other = pages["rosuvastatin"], records["rosuvastatin"], records["rapamycin"]
    lines = text.split("\n")
    item, pool = record["item"], record["pool"]

    shows = next(l for l in lines if l.startswith("**What this case shows.**"))
    assert lines.index(shows) < lines.index("## 2. The starting links")
    routes = item["routes"]
    assert item["protective"]["read_out"] == "best_route" and len(item["protective"]["best_route"]["nodes"]) == 2
    assert sum(1 for r in routes if r["combined"]) == 1 and len(set.intersection(*[set(r["units"]) for r in routes])) == 1
    assert set(pool["route_kinds"]) == {"direct", "biomarker"}
    papers = other["fold"]["papers"]
    assert not other["item"]["routes"] and other["item"]["animal_lifespan"]["routes"][0]["hops"] == 3
    for phrase in ("rests on one stored link, L1.", f"All {len(routes)} routes include a link that rests on the same study",
                   f"the {pool['size']} candidates' routes to the disease are {pool['route_kinds']['direct']} direct links and "
                   f"{pool['route_kinds']['biomarker']} routes through a biomarker", f"of {papers} papers, decide the score",
                   "[rapamycin page](rapamycin.md)"):
        assert phrase in shows, phrase

    # the builder is said to be what it is where the word first appears, and every link's file is a generated one
    first = next(l for l in lines if "builder" in l)
    assert "*the builder*: the scripts that build the knowledge-base files from ChEMBL, PubMed and the other sources" in first
    stored = list(record["links"].values()) + record["mechanism_walk"]["links"]
    for link in stored:
        header = (REPO / link["file"].split(":")[0]).read_text(encoding="utf-8").split("\n")[1]
        assert header.startswith(";; GENERATED by scripts/atlas/build_"), link["file"]

    # difference 5: the same revised pair is the conclusion of both branches, and the mix doubles its count
    five = next(l for l in lines if l.startswith("5. **Everything together.**"))
    pair_proof = "(merge/revision (by trialLink premise) (by approvalLink premise))"
    for k in K_VALUES:
        saved = _saved(k)
        line = next(l for l in (CHAINER_OUTPUT / f"k{k}.txt").read_text(encoding="utf-8").splitlines()
                    if l.startswith("(ANS rosuAll "))
        assert line.count(pair_proof) == 2 and f"(specializes {pair_proof} " in line and f" {pair_proof}) (" in line
        assert f"((: {pair_proof} " in next(l for l in (CHAINER_OUTPUT / f"k{k}.txt").read_text(encoding="utf-8").splitlines()
                                             if l.startswith("(ANS rosuTrialAndApproval "))
        pair = saved[("rosuTrialAndApproval", "CardiovascularDiseaseLowered")][0]
        both = saved[("rosuAll", "CardiovascularDiseaseLowered")][0]
        middle = saved[("rosuLdl", "LDLCholesterolLowered")][0]
        mixed = tvp.beta_modus_ponens(middle, pair, pair, float(k))
        assert math.isclose(mixed[1], both[1], abs_tol=1e-6)
        before, after = (c * k / (1 - c) for c in (pair[1], both[1]))
        shown = (f"{round(before):,}", f"{round(after):,}") if before >= 100 else (f"{before:.2f}", f"{after:.2f}")
        assert f"about {shown[0]} to about {shown[1]}" in five, (k, shown)
        assert f"{pair[1]:.4f}" in five and f"{both[1]:.4f}" in five and after > 1.5 * before
    questions = [l for l in lines[lines.index("## 7. Open questions for the PLN team"):lines.index("## How this page was made")]
                 if l[:2] in {f"{i}." for i in range(1, 10)}]
    assert len(questions) == 7 and "once per branch" in questions[-1] and "`(LDLCholesterolLowered)`" in questions[-1]
    assert "have not been verified against the paper" in text and "recalled from memory" not in text


# ── rapamycin ───────────────────────────────────────────────────────────────────

def test_rapamycin_rows_and_fold_equal_the_drugage_lift_and_revision(pages, records):
    text, record = pages["rapamycin"], records["rapamycin"]
    tables = _tables(text)
    constants, knobs = record["constants"], record["constants"]["drugage"]
    rows = {r["row"].split("_")[1]: r for r in record["drugage_rows"]}
    shown = tables["2.1"][2]
    assert len(shown) == sum(1 for r in rows.values() if r["itp"])
    for row in shown:
        r = rows[row[0].split()[0]]
        assert r["itp"] and row[1] == r["paper"].split("_")[1] and float(row[5]) == r["change_percent"]
        strength = abs(r["change_percent"]) / (abs(r["change_percent"]) + knobs["lifespan_half_saturation"])
        tier = "ITP_Positive" if r["significance"] == "Significant" else "ITP_Negative"
        assert _same_tv(_pairs(row[7])[0], (strength, constants["tiers"][tier]["value"])), row
        assert (row[6] == "yes") == (r["significance"] == "Significant")

    fold = record["fold"]
    members = next(i for i in fold["items"] if i["sign"] == "Neg")["members"]
    assert len(tables["2.2"][2]) == len(members) == fold["papers"]
    starred = {row[0].split()[0] for row in shown if "★" in row[0]}
    assert starred == {m["row"].split("_")[1] for m in members if m["itp"]}
    weights = []
    for row, m in zip(tables["2.2"][2], members):
        r = rows[row[3]]
        assert row[0] == m["paper"].split("_")[1] == r["paper"].split("_")[1]
        strength = abs(r["change_percent"]) / (abs(r["change_percent"]) + knobs["lifespan_half_saturation"])
        if r["itp"]:
            tier, gate = ("ITP_Positive" if r["significance"] == "Significant" else "ITP_Negative"), 1.0
        else:
            clade = "Vertebrate" if r["species"] == "Mus_musculus" else "Invertebrate"
            tier, gate = knobs["clade_categories"][clade], knobs["significance_gates"][r["significance"]]
        confidence = constants["tiers"][tier]["value"] * gate
        assert _ticks(row[6]) == [tier]
        assert _same_tv(_pairs(row[7])[0], (strength, confidence)), row
        assert math.isclose(m["strength"], strength, abs_tol=1e-12) and math.isclose(m["confidence"], confidence, abs_tol=1e-12)
        assert _near(float(row[8]), confidence / (1 - confidence))
        weights.append(confidence / (1 - confidence))
    pooled = df.fold_truth_values([(m["strength"], m["confidence"]) for m in members])
    m1 = record["item"]["animal_lifespan"]["routes"][0]["evidence"][0]
    assert math.isclose(pooled[0], m1["strength"], abs_tol=1e-12) and math.isclose(pooled[1], m1["confidence"], abs_tol=1e-12)
    assert f"The result is M1 = ({pooled[0]:.4f}, {pooled[1]:.4f}), with W = {sum(weights):.2f}." in text
    for row, w in zip(tables["2.2"][2], weights):
        assert _near(_number(row[9]), 100 * w / sum(weights), 1)


def test_rapamycin_rule_applications_and_rule_sets(pages, records):
    text, record = pages["rapamycin"], records["rapamycin"]
    tables = _tables(text)
    route = record["item"]["animal_lifespan"]["routes"][0]
    assert _ticks(tables["3.1"][0].split("(links")[0]) == route["nodes"]
    engine = _check_rule_table(tables["3.1"], route, record["constants"])
    _check_readout(tables["3.2"][2][0], engine)
    check = record["item"]["trace"]["check"]
    assert len(engine["applications"]) == check["applications"] == check["reproduced"] and check["mismatched"] == 0
    item = record["item"]
    assert math.isclose(item["score"], route["strength"] * route["confidence"], abs_tol=1e-12)
    answer = dict((row[0], row[1]) for row in tables["1.1"][2])
    assert _near(float(answer["Score"]), item["score"])
    assert answer["Rank"].startswith(f"{item['rank']} of {record['pool']['size']} scored candidates; {item['section_rank']} of ")
    assert _same_tv(_pairs(answer["Protective side"])[0], (route["strength"], route["confidence"]))

    links = [(e["strength"], e["confidence"]) for e in route["evidence"]]
    policies = _policies(record["constants"])
    for row, label in zip(tables["4.1"][2], POLICY_COLUMNS):
        v = policies[label].route(links)
        for cell, step in zip(row[1:4], v.steps):
            shown, rng = _shown_valuation(cell)
            assert _same_tv(shown, (step["strength"], step["confidence"])), (row, step)
            if rng is not None:
                assert _near(rng[1], step["strength_range"][1])
        assert _near(float(row[4]), v.value)
    assert _same_tv(_pairs(tables["4.1"][2][0][3])[0], (route["strength"], route["confidence"]))
    ranks = {p["policy"]: p for p in record["policy_ranks"]}
    for row, label in zip(tables["4.2"][2], POLICY_COLUMNS):
        p = ranks[label]
        assert _near(_number(row[1]), p["score"]) and int(row[2]) == p["rank"] and int(row[3]) == p["section_rank"]
        assert row[4] == p["first"]


def test_rapamycin_chainer_table_equals_the_saved_answers_and_the_fold(pages, records):
    record = records["rapamycin"]
    tables = _tables(pages["rapamycin"])
    saved = {k: _saved(k) for k in K_VALUES}
    route = record["item"]["animal_lifespan"]["routes"][0]
    links = [(e["strength"], e["confidence"]) for e in route["evidence"]]
    rows = tables["5.1"][2]
    assert {_ticks(r[0])[0] for r in rows} == {"rapaFold", "rapaRoute", "rapaRouteComplete", "rapaEndToEnd"}
    for row in rows:
        key = (_ticks(row[0])[0], _ticks(row[2])[0])
        for cell, k in zip(row[4:6], K_VALUES):
            answers = saved[k][key]
            assert len(answers) == 1 and _same_tv(_pairs(cell)[0], answers[0]), (row, k)
    statements = ["AnimalLifespanRaised", "LifespanRaised", "MortalityLowered"]
    for k in K_VALUES:
        fold = saved[k][("rapaFold", statements[0])][0]
        assert math.isclose(fold[0], links[0][0], abs_tol=1e-12) and math.isclose(fold[1], links[0][1], abs_tol=1e-12)
        port = tvp.value_route(links, "beta_variance", k=float(k))
        for statement, step in zip(statements, port.steps):
            for case in ("rapaRoute", "rapaEndToEnd"):
                got = saved[k][(case, statement)][0]
                assert math.isclose(got[0], step["strength"], abs_tol=1e-9), (case, statement, k)
                assert math.isclose(got[1], step["confidence"], abs_tol=1e-9), (case, statement, k)


def test_rapamycin_size_tables(pages, records, inputs):
    record = records["rapamycin"]
    tables = _tables(pages["rapamycin"])
    route = record["item"]["animal_lifespan"]["routes"][0]
    tiers = record["constants"]["tiers"]
    wanted = [tiers["ITP_Positive"]["value"], route["evidence"][0]["confidence"], route["evidence"][1]["confidence"]]
    for row, c in zip(tables["6.1"][2], wanted):
        assert _near(float(row[1]), c)
        for cell, k in zip(row[2:4], K_VALUES):
            assert _near(_number(cell), c * k / (1 - c), 2)
    quote = inputs.quotes["papers"][0]
    row = tables["6.2"][2][0]
    assert _number(row[0]) == quote["size"]["value"] and str(quote["size"]["value"]) in quote["size"]["quote"]
    for cell, k in zip(row[2:4], K_VALUES):
        assert _near(float(cell), quote["size"]["value"] / (quote["size"]["value"] + k), 6)
    assert quote["size"]["quote"] in pages["rapamycin"]


# ── resveratrol ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def resveratrol(records) -> dict:
    return {"page": (PAGES_DIR / "resveratrol.md").read_text(encoding="utf-8"), "record": records["resveratrol"]}


def _signed(cell: str) -> float:
    """A net as the page prints it: a plus sign or a typographic minus, then the number."""
    return float(cell.replace("−", "-").replace("+", ""))


def _weight(confidence: float) -> float:
    return confidence / (1.0 - confidence)


def _row_truth_value(r: dict, constants: dict) -> tuple:
    """The DrugAge row rule from the constants alone: (strength, tier, gate, confidence)."""
    knobs = constants["drugage"]
    strength = abs(r["change_percent"]) / (abs(r["change_percent"]) + knobs["lifespan_half_saturation"])
    if r["itp"]:
        tier, gate = ("ITP_Positive" if r["significance"] == "Significant" else "ITP_Negative"), 1.0
    else:
        tier, gate = r["tier"], knobs["significance_gates"][r["significance"]]
    return strength, tier, gate, constants["tiers"][tier]["value"] * gate


def _variant(record: dict, scope: str, convention: str) -> dict:
    (found,) = [v for v in record["fold_variants"] if v["scope"] == scope and v["zero_rows"] == convention]
    return found


def _side_of(variant: dict, sign: str):
    return next((s for s in variant["sides"] if s["sign"] == sign), None)


def test_resveratrol_page_reproduces_the_figures_of_the_database_document(resveratrol):
    """The figures the page was asked to reproduce, written here as the database document gives them."""
    text, tables = resveratrol["page"], _tables(resveratrol["page"])
    assert "holds 170 rows for resveratrol from 37 papers in 12 species" in text
    assert "lifespan went up in 89 rows, down in 58, and did not change at all in 23" in text
    first = tables["1.1"][2][0]
    assert _pairs(first[1]) == [(0.2454, 0.874)] and _pairs(first[2]) == [(0.094, 0.8307)] and _signed(first[3]) == 0.1363
    sums = {row[0]: row[1:] for row in tables["3.3"][2]}
    assert sums["Papers"] == ["35", "10"]
    assert sums["Total weight, W = Σ w"] == ["33.6578", "11.9792"] and sums["Σ w·s"] == ["8.2584", "1.1264"]
    assert [float(x) for x in sums["Pooled confidence, W / (W + 1)"]] == [0.9711, 0.923]
    assert "a final strength of net / confidence = 0.156." in text
    by_convention = {_ticks(row[0])[0]: row for row in tables["4.1"][2]}
    assert [_signed(by_convention[c][5]) for c in ("both", "protective", "neither")] == [0.1363, -0.046, 0.0321]
    assert [by_convention[c][6] for c in ("both", "protective", "neither")] == ["protective", "harmful", "protective"]
    (mice,) = [row for row in tables["4.3"][2] if row[0] == "mice only" and _ticks(row[1]) == ["both"]]
    assert _pairs(mice[5]) == [(0.0652, 0.8526)] and mice[6] == "none" and _signed(mice[7]) == 0.0556 and mice[8] == "`no_effect`"
    pool = tables["4.2"][2]
    assert [row[0] for row in pool] == ["20974732", "22451473"] and [_pairs(row[3])[0] for row in pool] == [(0.0, 0.9), (0.1304, 0.9)]
    assert "= (0.0652, 0.9474)." in text


def test_resveratrol_rows_and_pools_equal_the_drugage_row_rule_and_revision(resveratrol):
    text, tables, record = resveratrol["page"], _tables(resveratrol["page"]), resveratrol["record"]
    constants, rows = record["constants"], record["drugage_rows"]
    by_id = {r["row"].split("_")[1]: r for r in rows}

    # Table 2.1: the rows by species
    shown = tables["2.1"][2]
    assert len(shown) == len({r["species"] for r in rows}) and sum(int(row[1]) for row in shown) == len(rows)
    for row in shown:
        mine = [r for r in rows if r["species"] == row[0].split(" (")[0].replace(" ", "_")]
        assert [int(x) for x in row[1:6]] == [len(mine), len({r["paper"] for r in mine}),
                                              sum(1 for r in mine if r["change_percent"] > 0),
                                              sum(1 for r in mine if r["change_percent"] < 0),
                                              sum(1 for r in mine if r["change_percent"] == 0)], row
        (tier,) = _ticks(row[6])
        assert tier in {_row_truth_value(r, constants)[1] for r in mine}
        assert float(row[6].split()[-1]) == constants["tiers"][tier]["value"]

    # Table 2.2: the mouse rows
    mouse = [r for r in rows if r["species"] == "Mus_musculus"]
    assert len(tables["2.2"][2]) == len(mouse)
    for row in tables["2.2"][2]:
        r = by_id[row[0].split()[0]]
        strength, _tier, _gate, confidence = _row_truth_value(r, constants)
        assert r["itp"] and row[1] == r["paper"].split("_")[1] and float(row[5]) == r["change_percent"]
        assert _same_tv(_pairs(row[7])[0], (strength, confidence)) and (row[6] == "yes") == (r["significance"] == "Significant")

    # Tables 3.1 to 3.3: each side's papers, weights and sums under today's convention
    fold = record["fold"]
    assert fold["zero_rows"] == df.DEFAULT_ZERO_ROWS == "both" and fold["rows"] == len(rows)
    assert fold["papers"] == len({r["paper"] for r in rows})
    sums = {row[0]: row[1:] for row in tables["3.3"][2]}
    discount = constants["drugage"]["chain_discount"]
    values = {}
    for column, (number, sign) in enumerate((("3.1", "Neg"), ("3.2", "Pos"))):
        (item,) = [i for i in fold["items"] if i["sign"] == sign]
        members = item["members"]
        assert len(tables[number][2]) == len(members)
        weights = []
        for row, m in zip(tables[number][2], members):
            r = by_id[row[3]]
            strength, tier, gate, confidence = _row_truth_value(r, constants)
            assert row[0] == m["paper"].split("_")[1] == r["paper"].split("_")[1] and float(row[4]) == r["change_percent"]
            assert (r["change_percent"] >= 0) if sign == "Neg" else (r["change_percent"] <= 0)
            assert int(row[2]) == sum(1 for x in rows if x["paper"] == r["paper"])
            assert _ticks(row[6]) == [tier] and _same_tv(_pairs(row[7])[0], (strength, confidence)), row
            assert math.isclose(m["strength"], strength, abs_tol=1e-12) and math.isclose(m["confidence"], confidence, abs_tol=1e-12)
            assert _near(float(row[8]), _weight(confidence))
            weights.append(_weight(confidence))
        for row, w in zip(tables[number][2], weights):
            assert _near(_number(row[9]), 100 * w / sum(weights), 1)
        total = sum(weights)
        weighted = sum(w * m["strength"] for w, m in zip(weights, members))
        zero = [w for w, m in zip(weights, members) if m["change_percent"] == 0]
        pooled = df.fold_truth_values([(m["strength"], m["confidence"]) for m in members])
        assert math.isclose(pooled[0], weighted / total, abs_tol=1e-9) and math.isclose(pooled[1], total / (total + 1), abs_tol=1e-9)
        assert math.isclose(pooled[0], item["strength"], abs_tol=1e-12) and math.isclose(pooled[1], item["confidence"], abs_tol=1e-12)
        (route,) = [r for r in record["item"]["animal_lifespan"]["routes"] if r["sign"] == sign]     # the link the ranker chained
        assert math.isclose(route["evidence"][0]["strength"], pooled[0], abs_tol=1e-9)
        assert math.isclose(route["evidence"][0]["confidence"], pooled[1], abs_tol=1e-9)
        assert [int(sums["Papers"][column]), int(sums["of them represented by a row of no change"][column])] == [len(members), len(zero)]
        assert _near(float(sums["Total weight, W = Σ w"][column]), total)
        cell = sums["Weight of the rows of no change"][column]
        assert _near(_number(cell), sum(zero)) and _near(float(cell.split("(")[1].split("%")[0]), 100 * sum(zero) / total, 1)
        assert _near(float(sums["Σ w·s"][column]), weighted)
        assert _near(float(sums["Pooled strength, Σ w·s / W"][column]), pooled[0])
        assert _near(float(sums["Pooled confidence, W / (W + 1)"][column]), pooled[1])
        assert _near(float(sums[f"Confidence after the {discount:.2f} discount"][column]), pooled[1] * discount)
        assert _near(float(sums["Strength × confidence"][column]), pooled[0] * pooled[1] * discount)
        values[sign] = (pooled[0], pooled[1] * discount)
    net = values["Neg"][0] * values["Neg"][1] - values["Pos"][0] * values["Pos"][1]
    assert math.isclose(net, fold["net"]["score"], abs_tol=1e-9)
    assert f"= +{net:.4f}. The protective side wins" in text
    assert f"a final strength of net / confidence = {net / values['Neg'][1]:.3f}." in text
    first = tables["1.1"][2][0]
    assert _same_tv(_pairs(first[1])[0], values["Neg"]) and _same_tv(_pairs(first[2])[0], values["Pos"]) and _near(_signed(first[3]), net)


def test_resveratrol_convention_and_species_tables_equal_the_recorded_folds(resveratrol):
    tables, record = _tables(resveratrol["page"]), resveratrol["record"]
    discount = record["constants"]["drugage"]["chain_discount"]
    rows = record["drugage_rows"]
    assert {(v["scope"], v["zero_rows"]) for v in record["fold_variants"]} == {
        (scope, c) for scope in CASES["resveratrol"]["fold_scopes"] for c in df.ZERO_ROW_CONVENTIONS}
    shown = {(row[0], _ticks(row[1])[0]): row for row in tables["4.3"][2]}
    detail = {_ticks(row[0])[0]: row for row in tables["4.1"][2]}
    assert len(shown) == len(record["fold_variants"]) and set(detail) == set(df.ZERO_ROW_CONVENTIONS)
    nets = {}
    for v in record["fold_variants"]:
        kept = [r for r in rows if v["species"] is None or r["species"] == v["species"]]
        row = shown[(v["scope"], v["zero_rows"])]
        assert [int(row[2]), int(row[3]), int(row[4])] == [len(kept), len({r["paper"] for r in kept}), len({r["species"] for r in kept})]
        value = {}
        for sign, cell in (("Neg", row[5]), ("Pos", row[6])):
            side = _side_of(v, sign)
            assert (cell == "none") == (side is None)
            if side is None:
                value[sign] = 0.0
                continue
            # where a row of no change is filed: on both sides, on neither, or on the protective side alone
            zeros = [m for m in side["members"] if m["change_percent"] == 0]
            if v["zero_rows"] == "neither" or (v["zero_rows"] == "protective" and sign == "Pos"):
                assert not zeros
            assert all((m["change_percent"] >= 0) if sign == "Neg" else (m["change_percent"] <= 0) for m in side["members"])
            assert len({m["paper"] for m in side["members"]}) == len(side["members"])              # one row per paper
            pooled = df.fold_truth_values([(m["strength"], m["confidence"]) for m in side["members"]])
            assert math.isclose(pooled[0], side["strength"], abs_tol=1e-12) and math.isclose(pooled[1], side["confidence"], abs_tol=1e-12)
            assert _same_tv(_pairs(cell)[0], (pooled[0], pooled[1] * discount))
            value[sign] = pooled[0] * pooled[1] * discount
            if v["scope"] == "all species":
                d = detail[v["zero_rows"]]
                papers, zero_papers = d[1 if sign == "Neg" else 3].replace("(", "").replace(")", "").split()
                assert [int(papers), int(zero_papers)] == [len(side["members"]), len(zeros)]
                assert _same_tv(_pairs(d[2 if sign == "Neg" else 4])[0], (pooled[0], pooled[1] * discount))
        net = value["Neg"] - value["Pos"]
        nets[(v["scope"], v["zero_rows"])] = net
        assert math.isclose(net, v["net"]["score"], abs_tol=1e-9) and _near(_signed(row[7]), net)
        assert row[8].strip("`") == v["net"]["direction"]
        if v["scope"] == "all species":
            assert _near(_signed(detail[v["zero_rows"]][5]), net) and detail[v["zero_rows"]][6] == v["net"]["direction"]
    # the point of the page: the same rows, and the sign of the net follows the convention
    assert nets[("all species", "both")] > 0 > nets[("all species", "protective")] and nets[("all species", "neither")] > 0
    assert _variant(record, "all species", "both")["default"] and record["fold"]["net"]["score"] == _variant(record, "all species", "both")["net"]["score"]

    # Table 4.2: the two mouse papers
    mice = _variant(record, "mice only", "both")
    (side,) = mice["sides"]
    assert len(tables["4.2"][2]) == len(side["members"])
    for row, m in zip(tables["4.2"][2], side["members"]):
        paper = [r for r in rows if r["paper"] == m["paper"] and r["species"] == "Mus_musculus"]
        assert row[0] == m["paper"].split("_")[1] and row[1] == ", ".join(f"{r['change_percent']:g}" for r in paper)
        assert row[2] == f"{m['row'].split('_')[1]}: {m['change_percent']:g}%" and m["row"] in {r["row"] for r in paper}
        assert _same_tv(_pairs(row[3])[0], (m["strength"], m["confidence"])) and _near(float(row[4]), _weight(m["confidence"]))
    assert all(r["significance"] != "Significant" for r in rows if r["species"] == "Mus_musculus") and mice["net"]["direction"] == "no_effect"


def test_resveratrol_rule_set_tables_equal_tv_policy(resveratrol):
    tables, record = _tables(resveratrol["page"]), resveratrol["record"]
    item = record["item"]
    second = tables["1.1"][2][1]
    assert _same_tv(_pairs(second[1])[0], (item["protective"]["strength"], item["protective"]["confidence"]))
    assert _same_tv(_pairs(second[2])[0], (item["harmful"]["strength"], item["harmful"]["confidence"]))
    assert _near(_signed(second[3]), item["score"])
    assert second[4].startswith(f"{item['rank']} of {record['pool']['size']} scored candidates; {item['section_rank']} of {record['pool']['in_section']} ")
    (route,) = [r for r in item["animal_lifespan"]["routes"] if r["sign"] == "Neg"]
    definition = route["evidence"][2]
    assert (definition["from"], definition["to"], definition["strength"], definition["confidence"]) == ("Lifespan", "Mortality", 1.0, 1.0)
    policies = _policies(record["constants"])

    def valued(variant: dict, policy) -> tuple:
        sides = {s["sign"]: policy.route([(s["strength"], s["confidence"]), (definition["strength"], definition["confidence"])])
                 for s in variant["sides"]}
        return sides, (sides["Neg"].value if "Neg" in sides else 0.0) - (sides["Pos"].value if "Pos" in sides else 0.0)

    base = _variant(record, "all species", "both")
    assert [_ticks(row[0])[0] + (row[0].split("`")[2].replace(", k = ", "(k=") + ")" if ", k = " in row[0] else "")
            for row in tables["5.1"][2]] == POLICY_COLUMNS
    for row, label in zip(tables["5.1"][2], POLICY_COLUMNS):
        sides, value = valued(base, policies[label])
        _check_valuation(row[1], sides["Neg"])
        _check_valuation(row[2], sides["Pos"])
        assert _near(_signed(row[3]), value), (row, value)
    assert math.isclose(valued(base, policies["legacy"])[1], base["net"]["score"], abs_tol=1e-9)     # the fold's own steps are `legacy`
    columns = [("all species", "both"), ("all species", "neither"), ("all species", "protective"), ("mice only", "both")]
    header = tables["5.2"][1][1:]
    assert [(h.split(",")[0].lower(), _ticks(h)[0]) for h in header] == columns
    for row, label in zip(tables["5.2"][2], POLICY_COLUMNS):
        values = [valued(_variant(record, *key), policies[label])[1] for key in columns]
        assert all(_near(_signed(cell), value) for cell, value in zip(row[1:], values)), (row, values)
        assert values[0] > 0 > values[2]                       # the sign changes with the convention under every rule set
    ranks = {p["policy"]: p for p in record["policy_ranks"]}
    assert len(tables["5.3"][2]) == len(POLICY_COLUMNS) == len(ranks)
    for row, label in zip(tables["5.3"][2], POLICY_COLUMNS):
        p = ranks[label]
        assert _near(_signed(row[1]), p["score"]) and [int(row[2]), int(row[3])] == [p["rank"], p["section_rank"]]


def test_resveratrol_chainer_table_equals_the_saved_answers_and_the_fold(resveratrol):
    tables, record = _tables(resveratrol["page"]), resveratrol["record"]
    pools = {i["sign"]: i for i in record["fold"]["items"]}
    (mice,) = _variant(record, "mice only", "both")["sides"]
    want = {"resvProtective": ("AnimalLifespanRaised", pools["Neg"]), "resvHarmful": ("AnimalLifespanLowered", pools["Pos"]),
            "resvMice": ("MouseLifespanRaised", mice)}
    rows = {_ticks(row[0])[0]: row for row in tables["6.1"][2]}
    assert set(rows) == set(want) | {"case4"}
    case_text = (CHAINER_CASES / "resveratrol.metta").read_text(encoding="utf-8")
    assert "(/ " not in case_text
    for case, (statement, side) in want.items():
        row = rows[case]
        ours = df.fold_truth_values([(m["strength"], m["confidence"]) for m in side["members"]])
        assert _ticks(row[2]) == [statement] and _same_tv(_pairs(row[3])[0], ours)
        assert sum(1 for line in case_text.splitlines() if not line.startswith(";") and f"({statement})" in line
                   and "(STV " in line) == len(side["members"])                                   # one fact per paper
        for cell, k in zip(row[4:6], K_VALUES):
            (saved,) = _saved(k)[(case, statement)]
            assert _same_tv(_pairs(cell)[0], saved)
            assert math.isclose(saved[0], ours[0], abs_tol=1e-9) and math.isclose(saved[1], ours[1], abs_tol=1e-9)
        assert "merge/revision" in row[6]
    # the fourth case of the earlier spike is the same mouse pool before the discount: its answer, from the spike's own files
    for cell, k in zip(rows["case4"][4:6], K_VALUES):
        lines = (REPO / "docs" / "pettachainer_spike" / "output" / f"k{k}.txt").read_text(encoding="utf-8").splitlines()
        (line,) = [l for l in lines if l.startswith("(ANS case4 ResveratrolExtendsMouseLifespan ")]
        s, c = line[line.rfind("(STV ") + 5:].split(")")[0].split()
        assert _same_tv(_pairs(cell)[0], (float(s), float(c)))
        assert _same_tv((float(s), float(c)), (mice["strength"], mice["confidence"]))


# ── the chainer's files ─────────────────────────────────────────────────────────

def test_every_question_in_a_case_file_has_one_answer_at_each_k():
    asked = []
    for name in ("rosuvastatin.metta", "rapamycin.metta", "resveratrol.metta"):
        for line in (CHAINER_CASES / name).read_text(encoding="utf-8").splitlines():
            if line.startswith("!(println! (ANS "):
                words = line.split()
                asked.append((words[2], words[3].strip("()")))
    assert len(asked) == len(set(asked)) and len(asked) > 20
    for k in K_VALUES:
        text = (CHAINER_OUTPUT / f"k{k}.txt").read_text(encoding="utf-8")
        lines = text.splitlines()
        assert lines[0] == f"; k = {k}" and lines[1].startswith("; PeTTaChainer ") and lines[2].startswith("; PeTTa ")
        assert "; rosuvastatin.metta" in lines and "; rapamycin.metta" in lines and "; resveratrol.metta" in lines
        answered = [(l.split()[1], l.split()[2].strip("()")) for l in lines if l.startswith("(ANS ")]
        assert sorted(answered) == sorted(asked)
    parsed = chainer.all_answers(CHAINER_OUTPUT)
    assert parsed[K_VALUES[0]]["header"][1] == parsed[K_VALUES[1]]["header"][1]          # one chainer commit for both k


def test_the_case_files_hold_only_truth_values_of_the_records(records, inputs):
    """Every `(STV s c)` a case file states is a recorded link, a fold member or the certain premise; the two-sided case
    takes its counts from the study record."""
    allowed = {(1.0, 1.0), (0.0, 1.0)}
    for record in records.values():
        for route in list(record["item"]["routes"]) + list((record["item"].get("animal_lifespan") or {}).get("routes") or ()):
            allowed |= {(e["strength"], e["confidence"]) for e in route["evidence"]}
        allowed |= {(l["strength"], l["confidence"]) for l in record["mechanism_walk"]["links"]}
        for it in (record.get("fold") or {}).get("items", ()):
            allowed |= {(m["strength"], m["confidence"]) for m in it["members"]}
        for variant in record.get("fold_variants") or ():
            allowed |= {(m["strength"], m["confidence"]) for side in variant["sides"] for m in side["members"]}
    for name in ("rosuvastatin.metta", "rapamycin.metta", "resveratrol.metta"):
        for line in (CHAINER_CASES / name).read_text(encoding="utf-8").splitlines():
            if line.startswith(";") or "(STV " not in line or "(/ " in line:
                continue
            s, c = line[line.rfind("(STV ") + 5:].split(")")[0].split()
            assert (float(s), float(c)) in allowed, line
    two = inputs.two_arm(CASES["rosuvastatin"]["count_illustration"])
    text = (CHAINER_CASES / "rosuvastatin.metta").read_text(encoding="utf-8")
    for side in ("with", "without"):
        assert f"(/ {float(two[side]['events'])!r} {float(two[side]['n'])!r})" in text


# ── with the engine ─────────────────────────────────────────────────────────────

# ── the GenAge page ─────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def genage() -> dict:
    return {"page": (PAGES_DIR / "genage.md").read_text(encoding="utf-8"), "record": load_json(GENAGE_RECORD)}


def _genage_table(part: str) -> list:
    """The rows of a GenAge table, read from the committed archive here and not by the recorder."""
    import csv
    import io
    import zipfile
    with zipfile.ZipFile(REPO / GENAGE[part]["archive"]) as z:
        return list(csv.DictReader(io.StringIO(z.read(GENAGE[part]["member"]).decode("utf-8-sig"))))


def test_genage_record_tables_equal_the_committed_archives(genage):
    tables, gene = _tables(genage["page"]), GENAGE["gene"]
    human, models = _genage_table("human"), _genage_table("models")
    mine = [r for r in human if r["symbol"] == gene]
    theirs = [r for r in models if r["symbol"].upper() == gene.upper()]
    assert len(mine) == 1 and len(theirs) == 1
    assert [(_ticks(r[0])[0], r[1]) for r in tables["1.1"][2]] == list(mine[0].items())
    assert [(_ticks(r[0])[0], r[1]) for r in tables["1.2"][2]] == list(theirs[0].items())

    counts = dict((r[0], r[1]) for r in tables["1.3"][2])
    reasons = [[w.strip() for w in r["why"].split(",") if w.strip()] for r in human]
    size = "avg lifespan change (max obsv)"
    roles = [r["longevity influence"] for r in models]
    assert _number(counts["Human records"]) == len(human) == 307
    assert _number(counts["Human records with more than one reason"]) == sum(1 for r in reasons if len(r) > 1)
    per_reason = dict(zip(_ticks(counts["Human records per reason"]),
                          [int(x.split()[-1]) for x in counts["Human records per reason"].split(";")]))
    assert per_reason == {w: sum(1 for r in reasons if w in r) for w in {w for r in reasons for w in r}}
    model_symbols = {r["symbol"].upper() for r in models}
    shared = next(v for k, v in counts.items() if k.startswith("Human records whose symbol"))
    assert _number(shared) == sum(1 for r in human if r["symbol"].upper() in model_symbols)
    assert _number(counts["Model-organism records"]) == len(models) == 2205
    assert _number(counts["Organisms"]) == len({r["organism"] for r in models})
    with_role = counts["Model-organism records with a stated role"]
    pro, anti = roles.count("Pro-Longevity"), roles.count("Anti-Longevity")
    assert _number(with_role) == pro + anti and f"({pro:,} pro-longevity, {anti:,} anti-longevity)" in with_role
    assert _number(counts["Model-organism records with a size"]) == sum(1 for r in models if r[size].strip())
    assert _number(counts["Model-organism records with a role and a size"]) == sum(
        1 for r in models if r[size].strip() and r["longevity influence"] in ("Pro-Longevity", "Anti-Longevity"))
    # the service's gene lookup returns the same two records
    lookup = genage["record"]["lookup"]["records"]
    assert [(r["source"], r["symbol"]) for r in lookup] == [("genage_human", gene), ("genage_models", theirs[0]["symbol"])]


def test_genage_atoms_are_what_the_parsers_write_and_carry_no_truth_value(genage, tmp_path):
    import importlib
    import zipfile
    shown: dict = {}
    lines = genage["page"].split("\n")
    start = lines.index("```metta")
    block = lines[start + 1:lines.index("```", start)]
    for where, atom in zip(block[0::2], block[1::2]):
        name, _, number = where[2:].rpartition(":")
        shown.setdefault(name, []).append((int(number), atom))
    assert set(shown) == {GENAGE["human"]["etl"], GENAGE["models"]["etl"]}
    for part in ("human", "models"):
        spec = GENAGE[part]
        source = tmp_path / spec["member"]
        with zipfile.ZipFile(REPO / spec["archive"]) as z:
            source.write_bytes(z.read(spec["member"]))
        out = tmp_path / Path(spec["etl"]).name
        importlib.import_module(spec["parser"]).generate(str(source), str(out))
        written = out.read_text(encoding="utf-8").splitlines()
        for number, atom in shown[spec["etl"]]:
            assert " ".join(written[number - 1].split()) == atom
        # every line the parser writes about the gene's rows is on the page, and none of them is a truth value
        rows = {read_atom(line)[1] for line in written
                if (read_atom(line) or [None])[0] == "InvolvesGene" and read_atom(line)[2].upper() == GENAGE["gene"]}
        about = [" ".join(line.split()) for line in written if read_atom(line) and read_atom(line)[1] in rows]
        assert about and set(about) <= {atom for _, atom in shown[spec["etl"]]}
        assert not any("stv" in tokens(atom) for _, atom in shown[spec["etl"]])


def test_genage_weights_equal_the_calibration_file_and_no_rule_calls_them(genage):
    tables, record = _tables(genage["page"]), genage["record"]
    tiers: dict = {}
    for line in (REPO / "kb/rules/epistemic_calibration.metta").read_text(encoding="utf-8").splitlines():
        atom = read_atom(line)
        if atom and atom[0] == "=" and isinstance(atom[1], list) and atom[1][0] == "evidence-confidence":
            tiers.setdefault(float(atom[2]), set()).add(atom[1][1])
    weights = {}
    for row in tables["2.1"][2]:
        basis, where = _ticks(row[0])[0], _ticks(row[2])[0]
        name, _, number = where.rpartition(":")
        atom = read_atom((REPO / "kb/rules" / name).read_text(encoding="utf-8").splitlines()[int(number) - 1])
        assert atom[:2] == ["=", ["selection-basis-confidence", basis]] and float(atom[2]) == float(row[1])
        assert set(_ticks(row[3])) == tiers.get(float(row[1]), set())
        weights[basis] = float(row[1])
    assert len(weights) == 9
    reasons = [w.strip() for w in record["source"]["human"]["record"]["why"].split(",")]
    assert reasons == ["mammal"] and weights["mammal"] == 0.65          # the figure of the database document for one reason
    assert f"so the number is {weights['mammal']:.2f}." in genage["page"]
    # CellAge shares InvolvesGene. Its rules do not read the GenAge-specific measurements.
    from core import pln_runner
    stack = {Path(p).name for p in pln_runner.full_kb_paths()}
    from kb_layout import curated_metta_paths
    for path in curated_metta_paths(REPO):
        for line in path.read_text(encoding="utf-8").splitlines():
            toks, atom = list(tokens(line)), read_atom(line)
            declared = bool(atom) and len(atom) > 1 and atom[0] in ("=", ":") and (
                isinstance(atom[1], list) and atom[1][:1] == ["selection-basis-confidence"] or atom[1] == "selection-basis-confidence")
            assert "selection-basis-confidence" not in toks or declared, (path.name, line)
            if path.name in stack and not (atom and atom[0] == ":"):
                assert not {"HasSelectionBasis", "HasLifespanEffect", "LifespanChangePercent"} & set(toks), (path.name, line)


def test_genage_query_and_ranker_tables_equal_the_record(genage):
    tables, record = _tables(genage["page"]), genage["record"]
    assert len(tables["3.1"][2]) == len(record["queries"]) == 7
    for row, q in zip(tables["3.1"][2], record["queries"]):
        assert row[1] == q["question"] and _ticks(row[2]) == [q["query"]]
        assert (_ticks(row[3]) if q["answers"] else row[3]) == (q["answers"] or "no answer")
    # the three names of the gene start no link; the one link that reaches the node comes from the drug
    starts = [q for q in record["queries"] if q["question"].startswith("Any link with a truth value that starts at")]
    assert len(starts) == 3 and not any(q["answers"] for q in starts)
    ranker = record["ranker"]
    item = ranker["item"]
    answer = dict((row[0], row[1]) for row in tables["3.2"][2])
    assert _near(float(answer["Score"]), item["score"])
    assert answer["Rank"] == f"{item['rank']} of {ranker['pool']['size']} scored candidates"
    assert _same_tv(_pairs(answer["Protective side"])[0], (item["protective"]["strength"], item["protective"]["confidence"]))
    assert answer["Harmful side"] == "none" and item["harmful"] is None and len(item["routes"]) == 1
    walk = ranker["mechanism_walk"]
    assert walk["ends"] == [record["node"]] and _ticks(answer["Links on no route"]) == [walk["links"][0]["atom"], walk["links"][0]["file"]]
    assert all(record["stack"]["genage_atoms"].values())
    assert {"genage_human_etl.metta", "genage_models_etl.metta"} <= set(record["stack"]["files"])
    assert ranker["response"]["relevance"]["cause_of_death"] == [] and not ranker["engine"]["mortality_in_score"]


def test_genage_proposal_equals_the_drugage_row_rule_and_tv_policy(genage, records):
    from ontology.drugage_scoring import load_knobs
    tables, record = _tables(genage["page"]), genage["record"]
    knobs = load_knobs(force=True)
    model = record["source"]["models"]["records"][0]["record"]
    change = float(model["avg lifespan change (max obsv)"])
    tier = knobs.clade_categories[knobs.species_clade[model["organism"].replace(" ", "_")]]
    g1 = (change / (change + knobs.halfsat), knobs.evidence_confidence[tier] * knobs.sig_gates["Unreported"])
    assert model["longevity influence"] == "Anti-Longevity"
    assert f"(Effect {record['node']} AnimalLifespan Neg (stv {g1[0]:.4f} {g1[1]:.2f}))" in genage["page"]
    # M2 and M3 are the links the ranker chained for rapamycin; the drug's link is the stored atom
    route = records["rapamycin"]["item"]["animal_lifespan"]["routes"][0]["evidence"]
    m2, m3 = (route[1]["strength"], route[1]["confidence"]), (route[2]["strength"], route[2]["confidence"])
    assert [route[1]["sign"], route[2]["sign"]] == ["Pos", "Neg"]
    constants = dict((row[0], row[1]) for row in tables["4.2"][2])
    assert _same_tv(_pairs(next(v for k, v in constants.items() if k.startswith("Step from animals")))[0], m2)
    assert _same_tv(_pairs(next(v for k, v in constants.items() if k.startswith("Definition")))[0], m3)
    assert _number(constants["Half-saturation of the lifespan change"]) == knobs.halfsat
    assert float(constants["Significance gate for an unreported significance"]) == knobs.sig_gates["Unreported"]
    drug = stv_of(read_atom(record["ranker"]["mechanism_walk"]["links"][0]["atom"]))

    policies = _policies(record["ranker"]["constants"])
    for row, label in zip(tables["4.3"][2], POLICY_COLUMNS):
        v = policies[label].route([g1, m2, m3])
        for cell, step in zip(row[1:4], v.steps):
            shown, rng = _shown_valuation(cell)
            assert _same_tv(shown, (step["strength"], step["confidence"])), (row, step)
            if rng is not None:
                assert _near(rng[1], step["strength_range"][1])
        assert _near(float(row[4]), v.value)
    for row, label in zip(tables["4.5"][2], POLICY_COLUMNS):
        v = policies[label].route([drug, g1, m2, m3])
        _check_valuation(row[1], v)
        assert _near(float(row[2]), v.value)
    weight = max(record["calibration"]["table"][w.strip()]["value"] for w in record["source"]["human"]["record"]["why"].split(","))
    for row, c in zip(tables["4.4"][2][:2], (g1[1], weight)):
        assert _near(float(row[1]), c)
        for cell, k in zip(row[2:], K_VALUES):
            assert _near(_number(cell), tvp.confidence_to_count(c, float(k)), 2)
    for cell, k in zip(tables["4.4"][2][2][2:], K_VALUES):
        assert _near(float(cell.split("= ")[1]), 1.0 / (1.0 + k))


@pytest.mark.petta
@requires_petta
@pytest.mark.skipif(not DRUGAGE_BUILD.is_file(), reason="build/drugage_etl.metta is missing (bash scripts/run_etl.sh)")
def test_the_committed_genage_record_is_what_the_engine_returns_today():
    from scripts.atlas.examples import record_genage
    assert record_genage.record_genage() == load_json(GENAGE_RECORD), "recorded/genage.json is out of date"


@pytest.mark.petta
@requires_petta
@pytest.mark.skipif(not DRUGAGE_BUILD.is_file(), reason="build/drugage_etl.metta is missing (bash scripts/run_etl.sh)")
def test_the_committed_records_are_what_the_ranker_returns_today():
    from scripts.atlas.examples import record as recorder
    for name in sorted(CASES):
        assert recorder.record_case(name) == load_json(RECORDED_DIR / f"{name}.json"), f"recorded/{name}.json is out of date"

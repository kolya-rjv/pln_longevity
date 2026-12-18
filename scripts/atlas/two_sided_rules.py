"""Two-arm trials stated as rules on both sides, with their counts (package B6 of
call_transcripts/action_points_2026-12-11.md).

Why this exists
---------------
A link of the atlas carries one pair of numbers: a strength, which is the size of the effect under the knowledge base's
own saturating map, and a confidence, which is the constant of its evidence tier (`epistemic_calibration.metta`). Neither
is a frequency, and nothing in the pair says how many people were observed.

Roman Treutlein's chainer, which the PLN team named as the interim standard on the call of 11 December, asks a rule for
something else: how often the consequent holds **with** the antecedent and how often **without** it, each with the
evidence count behind it. Finding 3 of the action points is that a two-arm trial already has that shape. This module
writes it down for every link where the abstract states it.

    .venv/bin/python -m scripts.atlas.two_sided_rules build            # write data/atlas/two_sided_rules.json
    .venv/bin/python -m scripts.atlas.two_sided_rules build --check    # write nothing; fail if the file is stale
    .venv/bin/python -m scripts.atlas.two_sided_rules render           # write docs/atlas_pln/TWO_SIDED_RULES.md
    .venv/bin/python -m scripts.atlas.two_sided_rules render --check

Where the numbers come from
---------------------------
`data/atlas/study_records.json` (package B2): one record per cited paper, read from its PubMed abstract, with the
sentence every field was read from, and each atlas link pointing at the outcome of that paper it rests on. The selection
is that file's own `two_sided` helper at its top level, `counts_and_sizes`: the number with the event **and** the size of
the group, for a treated and a comparison arm, of the outcome the link rests on. Nothing is re-read here and no abstract
is fetched: this module is arithmetic over B2's records, so a correction there flows through.

The two readings, both from the same two counts
-----------------------------------------------
A record holds both, side by side, because the call left open which one a strength should be (question 2):

`rule`     the rule on both sides, in the chainer's shape. u = P(outcome | treated) = events / n, from the treated arm;
           v = P(outcome | comparison), from the comparison arm; the confidence of each side from its own group size,
           c = n / (n + k), and of the rule as a whole from both groups. These are frequencies of the **outcome**: for a
           drug that works, u < v. They are not "how protective", and a route of them does not have the sign convention
           the ranker's routes have.

`effect`   the same two counts as the knowledge base's own quantity: the crude risk ratio u / v, mapped through
           `(hr->strength-saturating hr k)` with the k the cardiovascular file states, and the sign the counts give
           (Neg when u < v). This is directly comparable with the link's stored strength, and the comparison is the
           point: the stored number comes from an adjusted ratio in the note, this one from the two crude counts.

The confidence is reported at k = 1 (lib_pln, "Confidence at Uptake") and at k = 800 (PeTTaChainer's default), because
which k biomedical evidence should use is question 1 of the call and nobody has answered it. No k is preferred here.

What a record does not claim
----------------------------
* **The outcome is the one the link's note rests on**, which is often a trial's composite end point or death from any
  cause rather than the single disease the link names, and several links of one drug often share it. `outcome.links`
  says how many links of the paper rest on the same outcome.
* **The counts are crude**: the number with the event over the size of the group, with no adjustment, no person-time and
  no account of follow-up, so a ratio here can differ from the adjusted hazard ratio the note quotes. `effect.agrees`
  says whether the two land within `AGREEMENT` of each other.
* **A group's size is the denominator only where the abstract does not say the outcome was analysed in fewer people**;
  where it says so, B2 keeps the link at a lower level and it is not here.
* Nothing is inferred about a side the abstract does not state: there is no imputed "without" side anywhere in this file.

Nothing here reads a `.metta` file for a link's own numbers (B2's records already carry them) and nothing imports an
engine. `pln_chat/core/tv_policy.py` consumes the result through `pln_chat/core/atlas_tv.py`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "scripts.atlas"

from .study_records import (  # noqa: E402
    K_LIBPLN, K_PETTACHAINER, RECORDS, count_to_confidence, outcome_of, two_sided,
)

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "data" / "atlas" / "two_sided_rules.json"
DOC = REPO / "docs" / "atlas_pln" / "TWO_SIDED_RULES.md"
SCHEMA = "atlas-two-sided-rules/1"
#: the level of `two_sided` this module takes: a count and a denominator on both sides
LEVEL = "counts_and_sizes"
#: how close the crude ratio and the stored effect must be to be called agreeing (absolute, on the strength scale)
AGREEMENT = 0.05
#: the two readings of "how many observations is a confidence of 0.5 worth" the document carries
K_VALUES = (K_LIBPLN, K_PETTACHAINER)

for _p in (str(REPO / "pln_chat"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.atlas_evidence import hr_strength_saturating, load_confidences, read_k  # noqa: E402


class TwoSidedError(ValueError):
    """A record that cannot be stated on both sides (a count without its denominator, a zero comparison arm)."""


# ── one rule ────────────────────────────────────────────────────────────────────

def _side(row: dict, k_values: Iterable[float]) -> dict:
    """One arm as a side of the rule: the count, the size, the frequency, and the confidence that size is worth."""
    events, n = row.get("events"), row.get("n")
    if events is None or n is None:
        raise TwoSidedError(f"an arm without a count or a size cannot be a side of a rule: {row}")
    if not n > 0:
        raise TwoSidedError(f"an arm of no people cannot be a side of a rule: {row}")
    if not 0 <= events <= n:
        raise TwoSidedError(f"{events} with the event out of {n} is not a frequency: {row}")
    return {"arm": row.get("arm"), "label": row.get("label"), "events": events, "n": n,
            "strength": events / n,
            "confidence": {f"k={k:g}": count_to_confidence(float(n), float(k)) for k in k_values},
            "percent_stated": row.get("percent"), "rate_stated": row.get("rate"), "rate_unit": row.get("rate_unit")}


def rule_of(record: dict, pointer: dict, k_sat: float, k_values: Iterable[float] = K_VALUES) -> Optional[dict]:
    """The two-sided rule a link or fact of `record` states, or None when its outcome does not state both sides with
    their sizes. `k_sat` is the knowledge base's own half-saturation constant for a ratio."""
    outcome = outcome_of(record, pointer)
    both = two_sided(record, outcome)
    if not both or both["level"] != LEVEL:
        return None
    if len(both["treated"]) != 1 or len(both["comparison"]) != 1:
        raise TwoSidedError(f"{record['pmid']}: a rule is stated from one treated and one comparison arm; this outcome "
                            f"has {len(both['treated'])} and {len(both['comparison'])}")
    k_values = tuple(float(k) for k in k_values)
    with_side = _side(both["treated"][0], k_values)
    without_side = _side(both["comparison"][0], k_values)
    u, v = with_side["strength"], without_side["strength"]
    n_both = float(with_side["n"] + without_side["n"])
    rule = {
        "with": with_side, "without": without_side,
        "confidence": {f"k={k:g}": count_to_confidence(n_both, k) for k in k_values},
        "observations": {"treated": with_side["n"], "comparison": without_side["n"], "both": int(n_both),
                         "events": with_side["events"] + without_side["events"]},
    }
    if not v > 0.0:
        effect: dict[str, Any] = {"risk_ratio": None, "risk_difference": u - v, "strength": None, "sign": None,
                                  "why": "the comparison arm had no event, so there is no ratio to map"}
    else:
        ratio = u / v
        effect = {"risk_ratio": ratio, "risk_difference": u - v,
                  "strength": hr_strength_saturating(ratio, k_sat) if ratio > 0 else 1.0,
                  "sign": "Neg" if u < v else ("Pos" if u > v else "Zero"),
                  "why": f"(hr->strength-saturating {ratio:.6f} {k_sat:g}) of the crude risk ratio u / v"}
    return {"rule": rule, "effect": effect}


def _outcome_block(record: dict, pointer: dict, sharers: int) -> dict:
    outcome = outcome_of(record, pointer) or {}
    return {"index": pointer.get("outcome"), "name": outcome.get("name"), "role": outcome.get("role"),
            "links": sharers, "quote": outcome.get("quote")}


def _stored_block(link: dict) -> dict:
    stv = link.get("stv") or [None, None]
    return {"strength": stv[0], "confidence": stv[1], "category": link.get("category"),
            "source_kind": link.get("source_kind"), "effect": link.get("kb_effect")}


def _agreement(stored: dict, effect: dict) -> dict:
    """Whether the strength the two counts imply lands near the one the link stores, and the signed gap."""
    s, e = stored.get("strength"), effect.get("strength")
    if s is None or e is None:
        return {"agrees": None, "difference": None,
                "why": "the link stores no strength" if s is None else effect.get("why")}
    return {"agrees": abs(e - s) <= AGREEMENT, "difference": e - s,
            "why": f"the counts give {e:.6f}, the knowledge base stores {s:.6f}"}


# ── the file ────────────────────────────────────────────────────────────────────

def _key(entry: dict) -> tuple:
    return (str(entry.get("from")), str(entry.get("to")), str(entry.get("sign")), str(entry.get("pmid")))


def build(doc: dict, k_sat: Optional[float] = None, tiers: Optional[dict] = None) -> dict:
    """Every link and fact of the study records that states both sides with their sizes, as a two-sided rule."""
    k_sat = read_k() if k_sat is None else float(k_sat)
    tiers = load_confidences() if tiers is None else dict(tiers)
    links, facts, refused = [], [], []
    for record in doc.get("records") or []:
        pmid = record.get("pmid")
        shared: dict[Any, int] = {}
        for pointer in list(record.get("links") or []) + list(record.get("facts") or []):
            if pointer.get("outcome") is not None:
                shared[pointer["outcome"]] = shared.get(pointer["outcome"], 0) + 1
        for pointer in record.get("links") or []:
            try:
                built = rule_of(record, pointer, k_sat)
            except TwoSidedError as exc:
                refused.append({"pmid": pmid, "from": pointer.get("from"), "to": pointer.get("to"), "why": str(exc)})
                continue
            if built is None:
                continue
            stored = _stored_block(pointer)
            links.append({"from": pointer.get("from"), "to": pointer.get("to"), "sign": pointer.get("sign"),
                          "file": pointer.get("file"), "pmid": pmid,
                          "outcome": _outcome_block(record, pointer, shared.get(pointer.get("outcome"), 1)),
                          "stored": stored, **built,
                          "agreement": _agreement(stored, built["effect"]),
                          "tier_confidence": tiers.get(pointer.get("category"))})
        for pointer in record.get("facts") or []:
            try:
                built = rule_of(record, pointer, k_sat)
            except TwoSidedError as exc:
                refused.append({"pmid": pmid, "atom": pointer.get("atom"), "why": str(exc)})
                continue
            if built is None:
                continue
            facts.append({"kind": pointer.get("kind"), "atom": pointer.get("atom"), "file": pointer.get("file"),
                          "pmid": pmid,
                          "outcome": _outcome_block(record, pointer, shared.get(pointer.get("outcome"), 1)),
                          **built})
    links.sort(key=_key)
    facts.sort(key=lambda f: (str(f.get("kind")), str(f.get("atom")), str(f.get("pmid"))))
    agree = [x for x in links if x["agreement"]["agrees"] is not None]
    return {
        "schema": SCHEMA,
        "built_from": {"file": str(RECORDS.relative_to(REPO)), "schema": doc.get("schema"),
                       "records": len(doc.get("records") or []), "sha256": _sha_of(RECORDS)},
        "selection": {"level": LEVEL,
                      "rule": "the outcome the link rests on states the number with the event and the size of the "
                              "group, for one treated and one comparison arm (scripts/atlas/study_records.py, "
                              "`two_sided`)"},
        "constants": {"k_saturation": k_sat, "k_values": list(K_VALUES), "agreement": AGREEMENT,
                      "tier_confidence": tiers},
        "formulas": {
            "with": "u = events / n of the treated arm; c = n / (n + k)",
            "without": "v = events / n of the comparison arm; c = n / (n + k)",
            "rule": "the rule's own confidence from both groups: c = (n_treated + n_comparison) / (... + k)",
            "effect": "s = x / (x + k_saturation), x = |ln (u / v)|; sign Neg when u < v",
        },
        "counts": {"links": len(links), "facts": len(facts), "papers": len({x["pmid"] for x in links}),
                   "refused": len(refused),
                   "agreeing_with_the_knowledge_base": sum(1 for x in agree if x["agreement"]["agrees"]),
                   "compared_with_the_knowledge_base": len(agree)},
        "links": links, "facts": facts, "refused": refused,
    }


def _sha_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _dump(data: dict) -> str:
    return json.dumps(data, indent=1, sort_keys=False, ensure_ascii=True) + "\n"


# ── the page ────────────────────────────────────────────────────────────────────

def _pct(x: Optional[float]) -> str:
    return "" if x is None else f"{100 * x:.1f}%"


def _num(x: Optional[float], places: int = 4) -> str:
    return "" if x is None else f"{x:.{places}f}"


def render(data: dict) -> str:
    """The page: what a two-sided rule is, the 46 links with both sides, and where the counts and the stored numbers
    part company."""
    k_sat = data["constants"]["k_saturation"]
    links, facts = data["links"], data["facts"]
    out: list[str] = []
    add = out.append
    add("# Two-arm trials as rules on both sides")
    add("")
    add("Generated by `scripts/atlas/two_sided_rules.py` from `data/atlas/study_records.json`; the numbers here are "
        "those of `data/atlas/two_sided_rules.json`. Package B6 of "
        "`call_transcripts/action_points_2026-12-11.md`. Nothing in it was re-read from a paper: it is arithmetic over "
        "the study records, so a correction there flows through.")
    add("")
    add("## What is stated here")
    add("")
    add(f"- **{data['counts']['links']} links** and **{data['counts']['facts']} facts** (`HumanNull`, "
        f"`CandidateReason`) rest on an outcome whose abstract gives the number with the event **and** the size of the "
        f"group on both sides. They come from **{data['counts']['papers']} papers**.")
    add(f"- Each is given twice from the same two counts: as a **rule on both sides** (the shape PeTTaChainer's "
        f"`CTVModusPonensFormula` asks for) and as an **effect** (the knowledge base's own quantity, the crude ratio "
        f"through `(hr->strength-saturating hr {k_sat:g})`).")
    add(f"- Of the {data['counts']['compared_with_the_knowledge_base']} links whose stored strength can be compared "
        f"with the one the counts imply, **{data['counts']['agreeing_with_the_knowledge_base']}** land within "
        f"{data['constants']['agreement']} of it.")
    add("- A confidence is given at **k = 1** (lib_pln, \"Confidence at Uptake\") and **k = 800** (PeTTaChainer's "
        "default). Which k biomedical evidence should use is question 1 of the call; neither is preferred here.")
    add("")
    add("## What a row does not say")
    add("")
    add("- The outcome is the one the **link's note** rests on, often a trial's composite end point or death from any "
        "cause rather than the single disease the link names. The `Links` column says how many links of that paper "
        "rest on the same outcome.")
    add("- The counts are **crude**: the number with the event over the size of the group, with no adjustment and no "
        "person-time, so the ratio here can differ from an adjusted hazard ratio quoted in a note.")
    add("- Nothing is imputed. A side the abstract does not state is not in this file at all.")
    add("")
    add("## The rules")
    add("")
    add("`u` is the frequency of the outcome in the treated arm, `v` in the comparison arm; `c` is the confidence the "
        "two group sizes are worth. The last two columns are the effect the counts imply and the strength the "
        "knowledge base stores, on the same scale.")
    add("")
    add("| Link | PMID | The outcome the counts are of | Links | u (treated) | v (comparison) | c, k=1 | c, k=800 | "
        "s from counts | s stored |")
    add("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for x in links:
        w, wo, eff = x["rule"]["with"], x["rule"]["without"], x["effect"]
        name = (x["outcome"]["name"] or "")[:52]
        add(f"| `{x['from']}>{x['to']}` | {x['pmid']} | {name} | {x['outcome']['links']} | "
            f"{w['events']}/{w['n']} ({_pct(w['strength'])}) | {wo['events']}/{wo['n']} ({_pct(wo['strength'])}) | "
            f"{_num(x['rule']['confidence']['k=1'])} | {_num(x['rule']['confidence']['k=800'])} | "
            f"{_num(eff['strength'])}{'' if eff['sign'] in (None, 'Neg') else ' ' + str(eff['sign'])} | "
            f"{_num(x['stored']['strength'])} |")
    add("")
    add("## Where the counts and the stored strength part company")
    add("")
    disagree = [x for x in links if x["agreement"]["agrees"] is False]
    if not disagree:
        add("None: every comparable link lands within the agreement tolerance.")
    else:
        add(f"{len(disagree)} of {data['counts']['compared_with_the_knowledge_base']} comparable links differ by more "
            f"than {data['constants']['agreement']} on the strength scale. The stored number comes from the adjusted "
            f"ratio in the link's note; the one here from the two crude counts of the same abstract.")
        add("")
        add("| Link | PMID | s from counts | s stored | Difference | The ratio the counts give |")
        add("| --- | --- | --- | --- | --- | --- |")
        for x in disagree:
            add(f"| `{x['from']}>{x['to']}` | {x['pmid']} | {_num(x['effect']['strength'])} | "
                f"{_num(x['stored']['strength'])} | {_num(x['agreement']['difference'], 4)} | "
                f"{_num(x['effect']['risk_ratio'])} |")
    add("")
    add("## Facts with both sides")
    add("")
    add("A `HumanNull` or a `CandidateReason` is not a link, but its trial has the same shape. A null's two sides are "
        "worth reading: they say how null the result was.")
    add("")
    add("| Fact | PMID | The outcome | u (treated) | v (comparison) | Ratio |")
    add("| --- | --- | --- | --- | --- | --- |")
    for f in facts:
        w, wo = f["rule"]["with"], f["rule"]["without"]
        atom = (f.get("atom") or "")[:70]
        add(f"| `{atom}` | {f['pmid']} | {(f['outcome']['name'] or '')[:40]} | "
            f"{w['events']}/{w['n']} ({_pct(w['strength'])}) | {wo['events']}/{wo['n']} ({_pct(wo['strength'])}) | "
            f"{_num(f['effect']['risk_ratio'])} |")
    add("")
    add("## How a rule is read by each rule set")
    add("")
    add("`pln_chat/core/tv_policy.py` takes a link as a `Rule` with both sides where this file has one, and as the "
        "stored pair where it does not:")
    add("")
    add("- `beta_variance` (PeTTaChainer's formulas) uses `(u, c_u)` as the \"with\" side and `(v, c_v)` as the "
        "\"without\" side, in place of the unknown `(0.5, 0.0)` it falls back to. Both the strength and the confidence "
        "of a conclusion change.")
    add("- `uptake_v1` (\"Confidence at Uptake\") uses `v` as the otherwise-rate `q0`, which it otherwise leaves "
        "unknown; its strength range collapses to a point wherever a rule has a \"without\" side.")
    add("- `legacy` and `libpln` have no \"without\" side in their formulas and are not affected.")
    add("")
    add("What that does to a conclusion is measured in `docs/atlas_pln/eval/TWO_SIDED_REPORT.md`.")
    add("")
    return "\n".join(out)


# ── the CLI ─────────────────────────────────────────────────────────────────────

def _load(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build", help="write the two-sided rules from the study records")
    p.add_argument("--records", type=Path, default=RECORDS)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--check", action="store_true", help="write nothing; fail if the stored file is not what it builds")

    p = sub.add_parser("render", help="write the page from the built file")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--doc", type=Path, default=DOC)
    p.add_argument("--check", action="store_true", help="write nothing; fail if the page is not up to date")

    args = ap.parse_args(argv)
    if args.command == "build":
        data = build(_load(args.records))
        text = _dump(data)
        if args.check:
            current = Path(args.out).read_text(encoding="utf-8") if Path(args.out).exists() else ""
            if current != text:
                print(f"{args.out} is not what the study records build; run `build`", file=sys.stderr)
                return 1
            print(f"{args.out}: up to date ({data['counts']['links']} links, {data['counts']['facts']} facts)")
            return 0
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"{args.out}: {data['counts']['links']} links, {data['counts']['facts']} facts, "
              f"{data['counts']['papers']} papers")
        return 0

    data = _load(args.out)
    text = render(data)
    if args.check:
        current = Path(args.doc).read_text(encoding="utf-8") if Path(args.doc).exists() else ""
        if current != text:
            print(f"{args.doc} is not up to date; run `render`", file=sys.stderr)
            return 1
        print(f"{args.doc}: up to date")
        return 0
    Path(args.doc).parent.mkdir(parents=True, exist_ok=True)
    Path(args.doc).write_text(text, encoding="utf-8")
    print(f"{args.doc}: {len(text.splitlines())} lines")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

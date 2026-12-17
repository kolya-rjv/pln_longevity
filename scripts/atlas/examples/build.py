"""Build the worked-example pages of docs/pln_examples from the recorded runs. Needs no engine and no chainer.

    python -m scripts.atlas.examples.build            write the chainer case files, the pages and the index
    python -m scripts.atlas.examples.build --cases    write the chainer case files only (before the chainer has run)
    python -m scripts.atlas.examples.build --check    write nothing; exit 1 if anything on disk differs

Where each part comes from:

* the ranker's run: docs/pln_examples/recorded/<case>.json, written by `python -m scripts.atlas.examples.record`
  (which needs PeTTa); for the GenAge page, recorded/genage.json, written by `python -m scripts.atlas.examples.record_genage`;
* study designs, sizes and effects: data/atlas/study_records.json, and recorded/full_text_quotes.json for a figure an
  abstract does not carry;
* the rule sets side by side: computed here by `core.tv_policy` from the recorded links;
* PeTTaChainer's answers: docs/pln_examples/chainer/output/k800.txt and k1.txt, written by `run_chainer_cases.sh`
  from the case files this module generates, and the spike's own committed output for its checks.

The same inputs give the same bytes: nothing here reads a clock, a random number or the network.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

from . import chainer
from .common import (CASES, CHAINER_CASES, CHAINER_OUTPUT, FULL_TEXT_QUOTES, GENAGE_RECORD, K_VALUES, PAGES_DIR, RECORDED_DIR,
                     REPO, SPIKE_OUTPUT, STUDY_NAMES, STUDY_RECORDS, load_json)


class BuildError(RuntimeError):
    """An input the pages need is missing or does not say what a page would claim."""


class Inputs:
    """Everything a page is built from, read once."""

    def __init__(self) -> None:
        self.records = {name: load_json(RECORDED_DIR / f"{name}.json") for name in sorted(CASES)}
        studies = load_json(STUDY_RECORDS)
        self.studies = {str(r["pmid"]): r for r in studies["records"]}
        self.quotes = load_json(FULL_TEXT_QUOTES)
        #: the GenAge page is about a gene and has its own record (`record_genage`)
        self.genage = load_json(GENAGE_RECORD)

    def study(self, pmid: str) -> dict:
        try:
            return self.studies[str(pmid)]
        except KeyError:
            raise BuildError(f"data/atlas/study_records.json has no record for PMID {pmid}") from None

    def two_arm(self, pmid: str) -> dict:
        """A trial whose record states both groups' events and sizes for its primary outcome, as the chainer case and
        the page use it."""
        record = self.study(pmid)
        read = record["read"]
        outcome = next(o for o in read["outcomes"] if o.get("role") == "primary")
        arms = {i: a for i, a in enumerate(read["arms"])}
        sides = {}
        for per in outcome.get("per_arm", ()):
            arm = arms[per["arm"]]
            if "events" not in per or "n" not in arm:
                raise BuildError(f"PMID {pmid}: the record does not state both groups' events and sizes")
            sides["with" if arm["role"] == "intervention" else "without"] = {"events": per["events"], "n": arm["n"],
                                                                             "label": arm["label"]}
        if set(sides) != {"with", "without"}:
            raise BuildError(f"PMID {pmid}: the record does not have one intervention and one control group")
        return {"pmid": str(pmid), "study": STUDY_NAMES[str(pmid)], "compound": record["links"][0]["from"],
                "outcome": outcome, "record": record, **sides}


def case_files(inputs: Inputs) -> dict[Path, str]:
    rosuvastatin = inputs.records["rosuvastatin"]
    rapamycin = inputs.records["rapamycin"]
    two_arm = inputs.two_arm(CASES["rosuvastatin"]["count_illustration"])
    protective = next(i for i in rapamycin["fold"]["items"] if i["sign"] == "Neg")
    files = chainer.case_files(chainer.rosuvastatin_cases(rosuvastatin, two_arm),
                               chainer.rapamycin_cases(rapamycin, protective["members"]),
                               chainer.resveratrol_cases(inputs.records["resveratrol"]))
    return {CHAINER_CASES / name: text for name, text in files.items()}


def page_files(inputs: Inputs) -> dict[Path, str]:
    from .page_genage import genage_page
    from .page_index import index_page
    from .page_rapamycin import rapamycin_page
    from .page_resveratrol import resveratrol_page
    from .page_rosuvastatin import rosuvastatin_page
    for k in K_VALUES:
        if not (CHAINER_OUTPUT / f"k{k}.txt").is_file():
            raise BuildError(f"docs/pln_examples/chainer/output/k{k}.txt is missing: run "
                             f"scripts/atlas/examples/run_chainer_cases.sh first")
    answers = chainer.all_answers(CHAINER_OUTPUT)
    spike = chainer.all_answers(SPIKE_OUTPUT)
    return {PAGES_DIR / "rosuvastatin.md": rosuvastatin_page(inputs, answers, spike),
            PAGES_DIR / "rapamycin.md": rapamycin_page(inputs, answers, spike),
            PAGES_DIR / "resveratrol.md": resveratrol_page(inputs, answers, spike),
            PAGES_DIR / "genage.md": genage_page(inputs),
            PAGES_DIR / "README.md": index_page(inputs, answers)}


def build(cases_only: bool = False) -> dict[Path, str]:
    inputs = Inputs()
    files = case_files(inputs)
    if not cases_only:
        files.update(page_files(inputs))
    return files


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cases", action="store_true", help="write the chainer case files only")
    parser.add_argument("--check", action="store_true", help="write nothing; exit 1 if a file on disk differs")
    args = parser.parse_args(argv)
    from .render import PageError
    try:
        files = build(cases_only=args.cases)
    except (BuildError, PageError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    stale = []
    for path, text in sorted(files.items()):
        rel = path.relative_to(REPO)
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                stale.append(rel)
            print(f"{rel}: {'differs' if rel in stale else 'up to date'}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            print(f"wrote {rel}")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())

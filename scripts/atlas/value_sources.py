"""Export provisional valuations without modifying curated or generated data."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pln_chat"))
from ontology.gene_index import gene_index
from ontology.valuation import Valuation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factors", type=Path, help="JSON object of named overrides with value and source")
    parser.add_argument("--mode", choices=("tier", "separate"), default="tier")
    args = parser.parse_args()
    config = json.loads(args.factors.read_text(encoding="utf-8")) if args.factors else None
    policy = Valuation(config, args.mode)
    index = gene_index()
    missing = [key for key, status in index.status.items() if not status.available]
    if missing:
        sys.exit(f"Cannot produce a complete source export. Missing tables: {missing}")
    for record in index.records:
        print(json.dumps({**record.as_dict(), "valuation": policy.gene(record)}, allow_nan=False))
    for record in policy.grimage():
        print(json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    main()

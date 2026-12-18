"""Write descriptive species effects to CSV. Run after scripts/run_etl.sh."""
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pln_chat"))
from ontology.drugage_selector import BUILD_DRUGAGE, load_rows
from ontology.drugage_species import pool_species


def main():
    if not BUILD_DRUGAGE.is_file():
        sys.exit("Run bash scripts/run_etl.sh to generate the full DrugAge table.")
    rows = load_rows(BUILD_DRUGAGE)
    results = pool_species(rows)
    writer = csv.writer(sys.stdout)
    writer.writerow(["compound", "species", "change_pct", "paper_count", "row_count", "papers"])
    for effect in results:
        writer.writerow([effect.compound, effect.species, effect.change_pct, len(effect.papers),
                         sum(len(p.row_ids) for p in effect.papers), " ".join(p.pmid for p in effect.papers)])
    print(f"{len(results)} compound/species pairs, {len(rows)} rows, "
          f"{sum(not r.scorable for r in rows)} missing changes excluded", file=sys.stderr)


if __name__ == "__main__":
    main()

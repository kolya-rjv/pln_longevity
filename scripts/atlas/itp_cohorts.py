"""Build a review sheet for ITP cohort counts from the DrugAge source archive."""
import csv
import io
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]


def main():
    with zipfile.ZipFile(ROOT / "data/drugage/dataset.zip") as archive:
        rows = csv.DictReader(io.StringIO(archive.read("drugage.csv").decode("utf-8-sig")))
        out = csv.writer(sys.stdout)
        fields = ["pubmed_id", "compound_name", "species", "strain", "gender", "age_at_initiation",
                  "dosage", "treatment_duration"]
        out.writerow(["row_id", *fields, "paper", "cohort_id", "treated_n", "control_id", "control_n",
                      "count_definition", "table_or_page"])
        for i, row in enumerate(rows):
            if row["ITP"].strip().lower() == "yes":
                out.writerow([f"DrugAgeRow_{i}", *(row[k] for k in fields),
                              f"https://pubmed.ncbi.nlm.nih.gov/{row['pubmed_id']}/", *[""] * 6])


if __name__ == "__main__":
    main()

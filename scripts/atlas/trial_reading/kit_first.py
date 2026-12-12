#!/usr/bin/env python3
"""First-pass kit: renders the drawn trials as text batches and checks a reader's answer file.

    python kit_first.py make  <snapshot.json> <out_dir> [--per 150]      (main session)
    python kit_first.py check <batch_NN.txt> <answers_NN.jsonl>           (reader)
"""
import json, sys, re
from pathlib import Path

REASONS = ("no_compound_test", "not_clinical", "no_atlas_area", "other_scope")

def clip(text, n):
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[:n].rstrip() + " [...]"

def render(nct, study, compounds):
    p = study["protocolSection"]
    ident = p.get("identificationModule", {})
    arms = p.get("armsInterventionsModule", {})
    lines = [f"### {nct} | drawn for: {', '.join(compounds)}"]
    title = ident.get("officialTitle") or ident.get("briefTitle") or ""
    if ident.get("acronym"):
        title += f" ({ident['acronym']})"
    lines.append(f"title: {clip(title, 300)}")
    lines.append("conditions: " + clip("; ".join(p.get("conditionsModule", {}).get("conditions") or []), 250))
    d = p.get("designModule", {})
    info = d.get("designInfo", {})
    lines.append(f"design: {info.get('interventionModel', '?')}, purpose {info.get('primaryPurpose', '?')}, "
                 f"enrolled {(d.get('enrollmentInfo') or {}).get('count', '?')}")
    for arm in arms.get("armGroups") or []:
        lines.append(f"arm [{arm.get('type', '?')}] {clip(arm.get('label'), 80)}: "
                     f"{clip('; '.join(arm.get('interventionNames') or []), 200)}"
                     + (f" -- {clip(arm.get('description'), 220)}" if arm.get("description") else ""))
    for iv in arms.get("interventions") or []:
        lines.append(f"intervention [{iv.get('type', '?')}] {clip(iv.get('name'), 80)}"
                     + (f": {clip(iv.get('description'), 160)}" if iv.get("description") else ""))
    for i, o in enumerate(p.get("outcomesModule", {}).get("primaryOutcomes") or [], 1):
        lines.append(f"primary outcome {i}: {clip(o.get('measure'), 300)}"
                     + (f" [{clip(o.get('timeFrame'), 80)}]" if o.get("timeFrame") else "")
                     + (f" -- {clip(o.get('description'), 350)}" if o.get("description") else ""))
    if not p.get("outcomesModule", {}).get("primaryOutcomes"):
        lines.append("primary outcome: (none registered)")
    return "\n".join(lines)

def make(snapshot, out_dir, per):
    snap = json.loads(Path(snapshot).read_text())
    by_trial = {}
    for symbol, m in snap["compounds"].items():
        for nct in m["trials"]:
            by_trial.setdefault(nct, []).append(symbol)
    ncts = sorted(snap["trials"])
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    for b, i in enumerate(range(0, len(ncts), per), 1):
        chunk = ncts[i:i + per]
        text = "\n\n".join(render(n, snap["trials"][n], sorted(by_trial[n])) for n in chunk)
        (out / f"batch_{b:02d}.txt").write_text(text + "\n")
    print(f"{len(ncts)} trials in {b} batches of up to {per}")

def ids_of(batch):
    return re.findall(r"^### (NCT\d{8}) \|", Path(batch).read_text(), flags=re.M)

def drawn_for(batch):
    return {m.group(1): m.group(2).split(", ") for m in re.finditer(r"^### (NCT\d{8}) \| drawn for: (.*)$", Path(batch).read_text(), flags=re.M)}

def check(batch, answers):
    want = ids_of(batch); drawn = drawn_for(batch)
    problems, seen = [], {}
    for n, line in enumerate(Path(answers).read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except Exception as exc:
            problems.append(f"line {n}: not JSON ({exc})"); continue
        nct = row.get("nct")
        if nct not in drawn:
            problems.append(f"line {n}: {nct} is not in this batch"); continue
        if nct in seen:
            problems.append(f"line {n}: {nct} answered twice")
        seen[nct] = row
        if row.get("decision") not in ("keep", "drop"):
            problems.append(f"line {n}: decision must be keep or drop")
        if row.get("decision") == "drop" and row.get("reason") not in REASONS:
            problems.append(f"line {n}: a drop needs a reason from {REASONS}")
        if row.get("decision") == "keep":
            cs = row.get("compounds")
            if not isinstance(cs, list) or not cs or any(c not in drawn[nct] for c in cs):
                problems.append(f"line {n}: a keep names the tested compound(s), taken from 'drawn for': {drawn[nct]}")
            if not row.get("area"):
                problems.append(f"line {n}: a keep names the atlas area of the primary outcome")
    missing = [n for n in want if n not in seen]
    print(f"{len(want)} trials in the batch, {len(seen)} answered, {len(missing)} still to answer, {len(problems)} problems")
    for p in problems[:40]:
        print("  " + p)
    if missing:
        print("  still to answer: " + ", ".join(missing[:15]) + (" ..." if len(missing) > 15 else ""))
    return 0 if not problems and not missing else 1

if __name__ == "__main__":
    if sys.argv[1] == "make":
        per = int(sys.argv[sys.argv.index("--per") + 1]) if "--per" in sys.argv else 150
        make(sys.argv[2], sys.argv[3], per)
    elif sys.argv[1] == "check":
        sys.exit(check(sys.argv[2], sys.argv[3]))

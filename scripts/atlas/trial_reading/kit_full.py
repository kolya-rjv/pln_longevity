#!/usr/bin/env python3
"""Full-reading kit: a trial's registry record, its posted primary-outcome results and its linked publications.

    python kit_full.py make <ncts.json> <first_pass.json> <out_dir> [--per 20]     (main session)
    python kit_full.py abstract <PMID> [<PMID> ...]                                 (reader: print abstracts)
    python kit_full.py area "<disease or event name>"                               (reader: which atlas area lists it)
    python kit_full.py check <batch_NN.txt> <answers_NN.jsonl>                      (reader)
"""
import json, re, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CACHE = REPO / "data/atlas/.cache/trial_outcomes"
SCOPE_AREAS = ("CardiovascularDisease", "CoronaryHeartDisease", "AcuteMyocardialInfarction", "Angina",
               "CongestiveHeartFailure", "PeripheralArterialDisease", "Stroke", "Hypertension", "Hypercholesterolemia",
               "Hyperlipidemia")
REASONS = ("no_compound_test", "not_clinical", "no_atlas_area", "other_scope", "no_result_readable")
LABELS = ("benefit", "null", "harm")
INLINE_ABSTRACTS = 3

def clip(text, n):
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[:n].rstrip() + " [...]"

def norm(text):
    return " ".join(str(text or "").split())

def abstracts():
    return json.loads((CACHE / "abstracts.json").read_text())

def abstract_text(entry):
    return " ".join((f"{p['label']}: " if p["label"] else "") + p["text"] for p in entry.get("abstract", []))

def linked(study):
    seen = {}
    for ref in study.get("protocolSection", {}).get("referencesModule", {}).get("references") or ():
        if ref.get("type") in ("RESULT", "DERIVED") and ref.get("pmid"):
            seen.setdefault(str(ref["pmid"]), ref["type"])
    return seen

def render_result(i, om):
    out = [f"posted result P{i}: {clip(om.get('title'), 300)}" + (f" [{clip(om.get('timeFrame'), 80)}]" if om.get("timeFrame") else "")]
    if om.get("description"):
        out.append(f"  description: {clip(om['description'], 500)}")
    if om.get("populationDescription"):
        out.append(f"  population analysed: {clip(om['populationDescription'], 200)}")
    groups = om.get("groups") or []
    out.append("  groups: " + "; ".join(f"{g['id']} = {clip(g.get('title'), 70)}" + (f" ({clip(g.get('description'), 140)})" if g.get("description") else "") for g in groups))
    for d in om.get("denoms") or []:
        out.append(f"  analysed ({d.get('units', '?')}): " + "; ".join(f"{c['groupId']} {c.get('value')}" for c in d.get("counts") or []))
    unit = f"{om.get('paramType', '')} {('with ' + om['dispersionType']) if om.get('dispersionType') else ''}, unit {om.get('unitOfMeasure', '?')}"
    rows = 0
    for cls in om.get("classes") or []:
        for cat in cls.get("categories") or []:
            if rows >= 14:
                break
            rows += 1
            name = " / ".join(x for x in (cls.get("title"), cat.get("title")) if x)
            vals = []
            for m in cat.get("measurements") or []:
                v = f"{m['groupId']} {m.get('value')}"
                if m.get("spread"):
                    v += f" (spread {m['spread']})"
                if m.get("lowerLimit") or m.get("upperLimit"):
                    v += f" ({m.get('lowerLimit')} to {m.get('upperLimit')})"
                vals.append(v)
            out.append(f"  values{' [' + clip(name, 90) + ']' if name else ''} ({norm(unit)}): " + "; ".join(vals))
    if rows >= 14:
        out.append("  (more value rows not shown)")
    for j, a in enumerate(om.get("analyses") or [], 1):
        if j > 8:
            out.append("  (more analyses not shown)")
            break
        bits = [f"groups {' vs '.join(a.get('groupIds') or [])}", str(a.get("nonInferiorityType", "")).lower().replace("_", " ")]
        if a.get("pValue"):
            bits.append(f"p-value {a['pValue']}" + (f" ({clip(a.get('pValueComment'), 160)})" if a.get("pValueComment") else ""))
        if a.get("paramType") or a.get("paramValue"):
            est = f"{a.get('paramType', 'estimate')} {a.get('paramValue', '?')}"
            if a.get("ciLowerLimit") or a.get("ciUpperLimit"):
                est += f", {a.get('ciPctValue', '?')}% CI {a.get('ciLowerLimit', '?')} to {a.get('ciUpperLimit', '?')}"
            bits.append(est)
        if a.get("statisticalMethod"):
            bits.append(f"method {a['statisticalMethod']}")
        for key in ("groupDescription", "nonInferiorityComment", "estimateComment", "statisticalComment"):
            if a.get(key):
                bits.append(f"{key}: {clip(a[key], 220)}")
        out.append(f"  analysis {j}: " + "; ".join(b for b in bits if b))
    if not om.get("analyses"):
        out.append("  (no statistical analysis posted for this outcome)")
    return out

def render(nct, study, compounds, table):
    p = study["protocolSection"]
    ident, status, arms = p.get("identificationModule", {}), p.get("statusModule", {}), p.get("armsInterventionsModule", {})
    lines = [f"### {nct} | drawn for: {', '.join(compounds)}"]
    title = ident.get("officialTitle") or ident.get("briefTitle") or ""
    if ident.get("acronym"):
        title += f" ({ident['acronym']})"
    lines.append(f"title: {clip(title, 300)}")
    lines.append("conditions: " + clip("; ".join(p.get("conditionsModule", {}).get("conditions") or []), 250))
    d = p.get("designModule", {})
    info = d.get("designInfo", {})
    lines.append(f"design: {info.get('interventionModel', '?')}, purpose {info.get('primaryPurpose', '?')}, masking "
                 f"{(info.get('maskingInfo') or {}).get('masking', '?')}, enrolled {(d.get('enrollmentInfo') or {}).get('count', '?')}")
    lines.append(f"status: {status.get('overallStatus')}" + (f"; why stopped: {clip(status.get('whyStopped'), 300)}" if status.get("whyStopped") else "")
                 + f"; start {(status.get('startDateStruct') or {}).get('date', '?')}, primary completion {(status.get('primaryCompletionDateStruct') or {}).get('date', '?')}")
    for arm in arms.get("armGroups") or []:
        lines.append(f"arm [{arm.get('type', '?')}] {clip(arm.get('label'), 80)}: {clip('; '.join(arm.get('interventionNames') or []), 200)}"
                     + (f" -- {clip(arm.get('description'), 260)}" if arm.get("description") else ""))
    for iv in arms.get("interventions") or []:
        lines.append(f"intervention [{iv.get('type', '?')}] {clip(iv.get('name'), 80)}" + (f": {clip(iv.get('description'), 200)}" if iv.get("description") else ""))
    prim = p.get("outcomesModule", {}).get("primaryOutcomes") or []
    for i, o in enumerate(prim, 1):
        lines.append(f"registered primary outcome {i}: {clip(o.get('measure'), 300)}" + (f" [{clip(o.get('timeFrame'), 80)}]" if o.get("timeFrame") else "")
                     + (f" -- {clip(o.get('description'), 400)}" if o.get("description") else ""))
    if not prim:
        lines.append("registered primary outcome: (none registered)")
    oms = [o for o in (study.get("resultsSection", {}).get("outcomeMeasuresModule", {}).get("outcomeMeasures") or []) if o.get("type") == "PRIMARY"]
    if study.get("hasResults"):
        if not oms:
            lines.append("posted results: results are posted but no outcome is marked primary")
        for i, om in enumerate(oms[:6], 1):
            lines += render_result(i, om)
        if len(oms) > 6:
            lines.append(f"(posted primary outcomes {7} to {len(oms)} not shown)")
    else:
        lines.append("posted results: none")
    pubs = linked(study)
    order = sorted(pubs, key=lambda q: (0 if pubs[q] == "RESULT" else 1, (table.get(q) or {}).get("year") or 9999, int(q)))
    lines.append(f"linked publications ({len(order)}):" + ("" if order else " none"))
    for q in order:
        e = table.get(q) or {}
        lines.append(f"  PMID {q} ({pubs[q]}, {e.get('year', '?')}) {clip(e.get('title'), 150)}" + ("" if e.get("abstract") else " [no abstract in PubMed]"))
    with_text = [q for q in order if (table.get(q) or {}).get("abstract")]
    if 0 < len(with_text) <= INLINE_ABSTRACTS:
        for q in with_text:
            lines.append(f"abstract of PMID {q}: {abstract_text(table[q])}")
    elif with_text:
        lines.append("  (abstracts not printed here: print the ones you need with the `abstract` command)")
    return "\n".join(lines)

def make(ncts_file, first_file, out_dir, per):
    ncts = sorted(set(json.loads(Path(ncts_file).read_text())))
    snap = json.loads((CACHE / "draw_scope1.json").read_text())
    drawn = {}
    for symbol, m in snap["compounds"].items():
        for nct in m["trials"]:
            drawn.setdefault(nct, []).append(symbol)
    table = abstracts()
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    blocks = {n: render(n, json.loads((CACHE / "records" / f"{n}.json").read_text()), sorted(drawn[n]), table) for n in ncts}
    # batches of about equal text size, in NCT order
    target = sum(len(b) for b in blocks.values()) / max(1, round(len(ncts) / per))
    batches, cur, size = [], [], 0
    for n in ncts:
        if cur and size + len(blocks[n]) > target * 1.08:
            batches.append(cur); cur, size = [], 0
        cur.append(n); size += len(blocks[n])
    if cur:
        batches.append(cur)
    for b, chunk in enumerate(batches, 1):
        (out / f"batch_{b:02d}.txt").write_text("\n\n".join(blocks[n] for n in chunk) + "\n")
    print(f"{len(ncts)} trials in {len(batches)} batches; chars per batch: {[sum(len(blocks[n]) for n in c) for c in batches]}; trials per batch: {[len(c) for c in batches]}")

def split(batch):
    text = Path(batch).read_text()
    out = {}
    for m in re.finditer(r"^### (NCT\d{8}) \| drawn for: (.*)$", text, flags=re.M):
        out[m.group(1)] = {"compounds": m.group(2).split(", "), "start": m.start()}
    ids = list(out)
    for i, n in enumerate(ids):
        end = out[ids[i + 1]]["start"] if i + 1 < len(ids) else len(text)
        out[n]["text"] = text[out[n]["start"]:end]
        out[n]["pmids"] = set(re.findall(r"^  PMID (\d+) \(", out[n]["text"], flags=re.M))
    return out

def check(batch, answers):
    trials = split(batch)
    table = abstracts()
    problems, seen = [], {}
    for n, line in enumerate(Path(answers).read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except Exception as exc:
            problems.append(f"line {n}: not JSON ({exc})"); continue
        nct = row.get("nct")
        if nct not in trials:
            problems.append(f"line {n}: {nct} is not in this batch"); continue
        if nct in seen:
            problems.append(f"line {n}: {nct} answered twice")
        seen[nct] = row
        t = trials[nct]
        recs = row.get("records")
        if not isinstance(recs, list) or not recs:
            problems.append(f"{nct}: needs a `records` list"); continue
        named = {r.get("compound") for r in recs}
        for c in t["compounds"]:
            if c not in named:
                problems.append(f"{nct}: no record for the drawn compound {c}")
        for r in recs:
            where = f"{nct} / {r.get('compound')}"
            if r.get("compound") not in t["compounds"]:
                problems.append(f"{where}: not a drawn compound of this trial ({t['compounds']})"); continue
            if r.get("include") is False:
                if r.get("reason") not in REASONS:
                    problems.append(f"{where}: an excluded record needs a reason from {REASONS}")
                continue
            if r.get("include") is not True:
                problems.append(f"{where}: `include` must be true or false"); continue
            if r.get("area") not in SCOPE_AREAS:
                problems.append(f"{where}: `area` must be one of {SCOPE_AREAS} (an area of another scope is an exclusion with reason other_scope)")
            if r.get("label") not in LABELS:
                problems.append(f"{where}: `label` must be one of {LABELS} (a result that cannot be read is an exclusion with reason no_result_readable)")
            for key in ("primary_outcome", "comparison", "quote", "source"):
                if not str(r.get(key) or "").strip():
                    problems.append(f"{where}: `{key}` is empty")
            src, quote = str(r.get("source") or ""), norm(r.get("quote"))
            if src == "posted":
                if quote and quote not in norm(t["text"]):
                    problems.append(f"{where}: the quote is not in the trial's record as printed in the batch (copy it exactly)")
            elif re.fullmatch(r"pmid:\d+", src):
                pmid = src[5:]
                if pmid not in t["pmids"]:
                    problems.append(f"{where}: PMID {pmid} is not a linked publication of this trial")
                elif quote and quote not in norm(abstract_text(table.get(pmid) or {})):
                    problems.append(f"{where}: the quote is not in the abstract of PMID {pmid} (copy it exactly; the title does not count)")
            else:
                problems.append(f"{where}: `source` must be \"posted\" or \"pmid:<number>\"")
    missing = [n for n in trials if n not in seen]
    print(f"{len(trials)} trials in the batch, {len(seen)} answered, {len(missing)} still to answer, {len(problems)} problems")
    for p in problems[:40]:
        print("  " + p)
    if missing:
        print("  still to answer: " + ", ".join(missing[:15]) + (" ..." if len(missing) > 15 else ""))
    return 0 if not problems and not missing else 1

def area(term):
    areas = json.loads((REPO / "data/atlas/risk_areas.json").read_text())["areas"]
    key = " ".join(term.lower().split())
    exact = [a["symbol"] for a in areas if key in (a.get("terms") or [])]
    part = sorted({(a["symbol"], t) for a in areas for t in (a.get("terms") or []) if key in t and t != key})[:25]
    print(f"areas whose term list holds exactly '{key}': {exact or 'none'}")
    if part:
        print("terms that contain it: " + "; ".join(f"{t} ({s})" for s, t in part))

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "make":
        per = int(sys.argv[sys.argv.index("--per") + 1]) if "--per" in sys.argv else 20
        make(sys.argv[2], sys.argv[3], sys.argv[4], per)
    elif cmd == "abstract":
        table = abstracts()
        for q in sys.argv[2:]:
            e = table.get(q)
            print(f"PMID {q} ({(e or {}).get('year', '?')}) {(e or {}).get('title', 'not in the cache')}")
            print("abstract: " + (abstract_text(e) if e and e.get("abstract") else "(none)"))
            print()
    elif cmd == "area":
        area(" ".join(sys.argv[2:]))
    elif cmd == "check":
        sys.exit(check(sys.argv[2], sys.argv[3]))

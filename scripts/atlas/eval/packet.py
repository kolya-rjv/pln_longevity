"""The blind clinician packet, its separate randomisation key, and the ratings import.

Per case, the top-10 lists of the PLN arm and the atlas-v2 arm are shown as "List 1" and "List 2";
which arm is which is decided by a seeded per-case shuffle and written only to the key file, in a
directory the packet never contains. Items show their name, arm-neutral evidence kinds and plain
evidence text (features.Candidate), never scores, ranks from other arms or arm names.

Outputs (packet_dir): index.html (print-friendly, offline, with an in-page rating form that saves a
JSON / CSV file), lists.csv, rating_sheet.csv, feedback_handoff/<case>.json (ALIS feedback tool).
Output (key_dir): blind_key.json.

The page's heading and opening sentence name the risk area of the cases: cardiovascular disease
(the wording of the first build, unchanged), one other area, or "several risk areas" when the
packet holds cases of more than one (each case title names its own).
"""
from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import random
import re
from pathlib import Path

from .common import dump_json, stable_int
from .feedback import build_handoff, handoff_entry, rating_to_review

BLIND_ARMS = ("pln", "atlas_v2")
LIST_LABELS = ("List 1", "List 2")
PREFERENCE_CHOICES = ("List 1", "List 2", "No preference")
ITEM_DECISIONS = ("Support", "Oppose", "Uncertain")


def display_name(name: str) -> str:
    s = name.replace("_", " ")
    s = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", s)
    return s.strip()


def assignment(seed: int, case_id: str) -> dict:
    """{'List 1': arm, 'List 2': arm}, reproducible from (seed, case_id)."""
    arms = list(BLIND_ARMS)
    random.Random(stable_int(seed, "blind-shuffle", case_id)).shuffle(arms)
    return dict(zip(LIST_LABELS, arms))


def _entry(cand, position: int) -> dict:
    return {"position": position, "item": display_name(cand.name), "item_id": cand.name,
            "kinds": cand.kinds(), "evidence": cand.evidence_text(),
            "pmids": [p["pmid"] for p in cand.features.human_papers if p.get("pmid")]}


def build_packet(cases: list[dict], packet_dir: Path, key_dir: Path, seed: int) -> dict:
    """cases: [{"case": Case.to_dict(), "title": str, "lists": {"pln": [...], "atlas_v2": [...]},
    "candidates": {name: Candidate}, "scope": optional str shown under the title (the same for both
    lists)}]. Returns the key (also written to key_dir)."""
    packet_dir, key_dir = Path(packet_dir), Path(key_dir)
    if key_dir.resolve() == packet_dir.resolve() or packet_dir.resolve() in key_dir.resolve().parents:
        raise ValueError("the key directory must not be inside the packet directory")
    packet_dir.mkdir(parents=True, exist_ok=True)
    key = {"seed": seed, "note": "Randomisation key for the blind packet. Never send this file with the packet.",
           "cases": {}}
    blinded = []
    for c in cases:
        cid = c["case"]["case_id"]
        assign = assignment(seed, cid)
        key["cases"][cid] = assign
        lists = {label: [_entry(c["candidates"][n], i + 1) for i, n in enumerate(c["lists"][arm][:10])]
                 for label, arm in assign.items()}
        blinded.append({"case_id": cid, "title": c["title"], "mechanisms": c["case"].get("mechanisms", []),
                        "condition": c["case"]["request"]["disease"], "lists": lists, "scope": c.get("scope")})

    # The risk areas of the cases, in plain words (a cardiovascular case carries none: None).
    areas = list(dict.fromkeys(c["case"].get("area_phrase") for c in cases))
    (packet_dir / "index.html").write_text(render_html(blinded, areas), encoding="utf-8")
    _write_csv(packet_dir / "lists.csv", ["case_id", "case", "list", "position", "item", "evidence_kinds", "evidence"],
               [[b["case_id"], b["title"], label, e["position"], e["item"], "; ".join(e["kinds"]), e["evidence"]]
                for b in blinded for label, entries in b["lists"].items() for e in entries])
    rows = []
    for b in blinded:
        rows.append([b["case_id"], "preference", "", "", "", "", "", ""])
        for label, entries in b["lists"].items():
            rows += [[b["case_id"], "item", label, e["position"], e["item"], e["item_id"], "", ""] for e in entries]
    _write_csv(packet_dir / "rating_sheet.csv",
               ["case_id", "row_type", "list", "position", "item", "item_id", "decision", "note"], rows)
    hand_dir = packet_dir / "feedback_handoff"
    for b in blinded:
        entries = [handoff_entry(b["case_id"], e["item_id"], e["evidence"], e["pmids"])
                   for entries in b["lists"].values() for e in entries]
        dump_json(hand_dir / f"{b['case_id']}.json", build_handoff(b["case_id"], b["condition"], entries))
    key["packet_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in sorted(packet_dir.glob("*")) if p.is_file()}
    dump_json(key_dir / "blind_key.json", key)
    return key


def _write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(header)
    w.writerows(rows)
    path.write_text(buf.getvalue(), encoding="utf-8")


_CSS = """
:root{--ink:#1d1d1f;--muted:#5f6368;--line:#d0d4da;--bg:#ffffff;--chip:#eef1f5}
body{font:14px/1.45 -apple-system,Segoe UI,Helvetica,Arial,sans-serif;color:var(--ink);background:var(--bg);margin:0;padding:16px}
main{max-width:1100px;margin:0 auto}
h1{font-size:22px;margin:0 0 8px}h2{font-size:17px;margin:0 0 4px}
.muted{color:var(--muted)}.case{border-top:2px solid var(--ink);padding-top:12px;margin-top:28px}
.lists{display:grid;grid-template-columns:1fr 1fr;gap:16px}
@media (max-width:760px){.lists{grid-template-columns:1fr}}
table{width:100%;border-collapse:collapse}td,th{border-bottom:1px solid var(--line);padding:6px 4px;vertical-align:top;text-align:left}
th{font-size:12px;color:var(--muted);font-weight:600}
.chip{display:inline-block;background:var(--chip);border-radius:3px;padding:0 5px;margin:1px 2px 1px 0;font-size:11px}
.ev{font-size:12px;color:var(--muted)}.rate label{display:block;font-size:12px;white-space:nowrap}
input[type=text]{width:100%;box-sizing:border-box;font:inherit;font-size:12px;border:1px solid var(--line);padding:2px}
.pref{margin-top:10px;padding:8px;border:1px solid var(--line)}.pref label{margin-right:16px}
.noprint{margin:16px 0}button{font:inherit;padding:6px 12px;margin-right:8px}
@media print{body{padding:0}.noprint{display:none}.case{break-before:page}input[type=text]{border:none;border-bottom:1px solid #999}}
"""

_JS = """
function collect(){var out=[];document.querySelectorAll('[data-case]').forEach(function(sec){
 var cid=sec.getAttribute('data-case');var p=sec.querySelector('input[name="pref-'+cid+'"]:checked');
 out.push({case_id:cid,row_type:'preference',list:'',position:'',item:'',item_id:'',decision:p?p.value:'',
  note:(sec.querySelector('input[name="prefnote-'+cid+'"]')||{}).value||''});
 sec.querySelectorAll('tr[data-item]').forEach(function(tr){var n=tr.getAttribute('data-name');
  var d=tr.querySelector('input[type=radio]:checked');out.push({case_id:cid,row_type:'item',list:tr.getAttribute('data-list'),
  position:tr.getAttribute('data-pos'),item:tr.getAttribute('data-label'),item_id:tr.getAttribute('data-item'),
  decision:d?d.value:'',note:(tr.querySelector('input[type=text]')||{}).value||''});});});return out;}
function save(kind){var rows=collect();var who=document.getElementById('reviewer').value||'';var blob,name;
 if(kind==='json'){blob=new Blob([JSON.stringify({reviewer:who,ratings:rows},null,1)],{type:'application/json'});name='ratings.json';}
 else{var h=['case_id','row_type','list','position','item','item_id','decision','note'];
  var q=function(v){v=String(v==null?'':v);return '"'+v.replace(/"/g,'""')+'"';};
  var lines=[h.join(',')].concat(rows.map(function(r){return h.map(function(k){return q(r[k]);}).join(',');}));
  blob=new Blob([lines.join('\\n')+'\\n'],{type:'text/csv'});name='rating_sheet_completed.csv';}
 var a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=name;document.body.appendChild(a);a.click();a.remove();}
"""


def _heading(areas: list | None) -> tuple[str, str]:
    """(what the page is about, what the PC groups drive) for the cases' risk areas. `areas` holds each
    area in plain words; None stands for cardiovascular disease."""
    areas = list(dict.fromkeys(areas or [None]))
    if areas == [None]:
        return "cardiovascular disease", "the cardiovascular risk"
    if len(areas) == 1:
        return areas[0], f"the risk of {areas[0]}"
    return "several risk areas", "the risk named in the case title"


def render_html(blinded: list[dict], areas: list | None = None) -> str:
    e = html.escape
    about, drives = _heading(areas)
    out = ["<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">",
           "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">",
           "<title>Intervention list review</title><style>", _CSS, "</style></head><body><main>",
           f"<h1>Intervention list review: {e(about)}</h1>",
           "<p>Each case below describes a patient group by sex, risk window and the LinAge2 PC groups that drive "
           f"{e(drives)}. Two candidate lists were produced for each case by two different methods from "
           "the same pool of candidates and the same evidence. Which list is shown first was shuffled for each case.</p>",
           "<p>For every case: (1) say which list you would rather start from; (2) for each item, mark Support, "
           "Oppose or Uncertain for keeping it on a research list for this patient group, with an optional note. "
           "An item may appear in both lists; rate it where it appears.</p>",
           "<p>Reviewer: <input type=\"text\" id=\"reviewer\" style=\"width:240px\"></p>",
           "<div class=\"noprint\"><button onclick=\"save('json')\">Save ratings (JSON)</button>"
           "<button onclick=\"save('csv')\">Save ratings (CSV)</button>"
           "<span class=\"muted\">Saving works offline; return the saved file. On paper, tick and write by hand.</span></div>"]
    for b in blinded:
        cid = e(b["case_id"])
        out.append(f"<section class=\"case\" data-case=\"{cid}\"><h2>{e(b['title'])}</h2>")
        out.append(f"<p class=\"muted\">Case {cid}. Mechanisms listed for these PC groups: "
                   f"{e(', '.join(b['mechanisms']) or 'none determined')}.</p>")
        if b.get("scope"):
            out.append(f"<p class=\"muted\">{e(b['scope'])}</p>")
        out.append("<div class=\"lists\">")
        for label, entries in b["lists"].items():
            out.append(f"<div><h3>{e(label)}</h3><table><tr><th>#</th><th>Item and evidence</th><th>Rating</th></tr>")
            if not entries:
                out.append("<tr><td colspan=\"3\" class=\"muted\">This list is empty.</td></tr>")
            for it in entries:
                grp = f"r-{cid}-{label.replace(' ', '')}-{it['position']}"
                radios = "".join(f"<label><input type=\"radio\" name=\"{e(grp)}\" value=\"{d.lower()}\"> {d}</label>"
                                 for d in ITEM_DECISIONS)
                chips = "".join(f"<span class=\"chip\">{e(k)}</span>" for k in it["kinds"])
                out.append(f"<tr data-item=\"{e(it['item_id'])}\" data-label=\"{e(it['item'])}\" data-list=\"{e(label)}\" "
                           f"data-pos=\"{it['position']}\" data-name=\"{e(grp)}\"><td>{it['position']}</td>"
                           f"<td><strong>{e(it['item'])}</strong><br>{chips}<div class=\"ev\">{e(it['evidence'])}</div>"
                           f"<input type=\"text\" placeholder=\"note (optional)\"></td><td class=\"rate\">{radios}</td></tr>")
            out.append("</table></div>")
        prefs = "".join(f"<label><input type=\"radio\" name=\"pref-{cid}\" value=\"{e(p)}\"> {e(p)}</label>"
                        for p in PREFERENCE_CHOICES)
        out.append(f"</div><div class=\"pref\"><strong>Which list would you rather start from?</strong> {prefs}"
                   f"<input type=\"text\" name=\"prefnote-{cid}\" placeholder=\"why (optional)\"></div></section>")
    out += ["<script>", _JS, "</script></main></body></html>"]
    return "\n".join(out)


def read_ratings(path: Path) -> list[dict]:
    """A completed rating sheet: the CSV (rating_sheet.csv layout) or the JSON the page saves."""
    path = Path(path)
    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return list(data.get("ratings", data) if isinstance(data, dict) else data)
    return list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))))


def unblind_ratings(ratings: list[dict], key: dict, conditions: dict[str, str]) -> dict:
    """Join ratings with the key. Returns preference tallies per arm, item decisions per arm, the
    feedback-tool reviews (one per case and item; conflicting ratings of one item are reported and
    left out) and problems found."""
    prefs: dict[str, int] = {a: 0 for a in BLIND_ARMS} | {"no preference": 0, "missing": 0}
    decisions: dict[str, dict[str, int]] = {a: {"support": 0, "oppose": 0, "uncertain": 0, "blank": 0} for a in BLIND_ARMS}
    per_item: dict[tuple, set] = {}
    notes: dict[tuple, str] = {}
    problems = []
    for r in ratings:
        cid = r.get("case_id", "")
        assign = key["cases"].get(cid)
        if assign is None:
            problems.append(f"rating for unknown case {cid!r}")
            continue
        decision = (r.get("decision") or "").strip()
        if r.get("row_type") == "preference":
            if decision in assign:
                prefs[assign[decision]] += 1
            elif decision.lower() == "no preference":
                prefs["no preference"] += 1
            else:
                prefs["missing"] += 1
            continue
        arm = assign.get(r.get("list", ""))
        if arm is None:
            problems.append(f"{cid}: unknown list {r.get('list')!r}")
            continue
        d = decision.lower()
        decisions[arm][d if d in ("support", "oppose", "uncertain") else "blank"] += 1
        if d in ("support", "oppose", "uncertain"):
            k = (cid, r.get("item_id") or r.get("item"))
            per_item.setdefault(k, set()).add(d)
            if r.get("note"):
                notes[k] = (notes.get(k, "") + " " + r["note"]).strip()
    reviews = []
    for (cid, name), ds in sorted(per_item.items()):
        if len(ds) > 1:
            problems.append(f"{cid}: {name} rated {sorted(ds)} in the two lists; no review emitted")
            continue
        reviews.append(rating_to_review(cid, conditions.get(cid, ""), name, ds.pop(), notes.get((cid, name), "")))
    return {"preferences": prefs, "decisions": decisions, "reviews": reviews, "problems": problems}

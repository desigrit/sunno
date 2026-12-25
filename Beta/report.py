"""Static, offline report. Only test material is ever written to disk."""
from collections import defaultdict
from html import escape
import json
from statistics import median

from .engines import METHODS, words


def pct(values, q=50):
    a = sorted(x for x in values if x is not None)
    if not a:
        return None
    ix = (len(a)-1)*q/100
    lo = int(ix)
    return round(a[lo]+(a[min(lo+1,len(a)-1)]-a[lo])*(ix-lo), 1)


def coverage(clips, offset_ms):
    """Longest common subsequence prevents counting one word twice."""
    matched = total = 0
    for clip in clips:
        shown = {}
        for e in clip["events"]:
            if e["ms_at"] <= clip["duration_s"] * 1000 + offset_ms:
                if e["type"] in ("partial", "final", "correction", "discard"):
                    shown[e["id"]] = e.get("text", "") if e["type"] != "discard" else ""
        ref = words(clip["reference"])
        total += len(ref)
        row = [0] * (1+len(ref))
        for word in words(" ".join(shown[i] for i in sorted(shown))):
            prev, row = row, [0]
            for j, target in enumerate(ref):
                row.append(prev[j]+1 if target == word else max(row[-1], prev[j+1]))
        matched += row[-1]
    return 100 * matched / total if total else None


def first_event(clips, kinds, field):
    return pct(next((e[field] for e in c["events"] if e["type"] in kinds), None) for c in clips)


def metrics(runs):
    clips = [c for run in runs for c in run["clips"]]
    speech = [c for c in clips if c["words"]]
    total = sum(c["words"] for c in speech)
    calls = [e for c in clips for e in c["events"] if e["type"] == "inference"]
    jobs = [e for c in clips for e in c["events"] if e["type"] in ("job_draft", "job_final", "job_review")]
    groups = defaultdict(lambda: [0, 0])
    for c in speech:
        for group in {c["group"], c["accent"]}:
            groups[group][0] += c["errors"]
            groups[group][1] += c["words"]
    word_lags = [x for c in speech for x in c.get("word_lags_ms", [])]
    events = [e for c in clips for e in c["events"]]
    def device(key, func=pct):
        values = [r["gpu"][key] for r in runs if key in r.get("gpu", {})]
        return func(values) if values else None

    return dict(visible=coverage(speech, 0), later=coverage(speech, 1000),
                submit=first_event(speech, ("job_draft", "job_final"), "ms_at"),
                call=first_event(speech, ("inference",), "ms"),
                power=device("mean_watts"), peak_watts=device("peak_watts", max),
                busy=device("mean_gpu_percent"), energy=device("watt_hours"), vram=device("peak_device_mib", max),
                wer=sum(c["errors"] for c in clips)*100/total,
                initial=sum(c["initial_errors"] for c in clips)*100/total,
                revised=sum(c["retracted"] for c in speech)*100/total, words=total,
                issues=sum(len(c["issues"]) for c in clips),
                by_group={g: round(100*e/n, 3) for g,(e,n) in groups.items()},
                matching=pct(c["matching_ms"] for c in speech),
                misses=sum(c["matching_ms"] is None for c in speech),
                first=pct(c["first_ms"] for c in speech),
                p95=pct([c["first_ms"] for c in speech], 95),
                last=pct(c["final_ms"] for c in speech),
                settled=pct([c["settled_ms"] for c in speech], 95),
                gap=pct([c["gap_ms"] for c in speech], 95),
                lateness=max(c["pacing_ms"] for c in clips),
                lag=pct(word_lags), lag95=pct(word_lags, 95), aligned=len(word_lags),
                setup=median(r["setup_s"] for r in runs),
                memory=max(r["peak_mib"] for r in runs),
                queue95=pct([j["age_ms"] for j in jobs], 95),
                work=sum(c["processed_s"] for c in speech)/sum(c["duration_s"] for c in speech),
                reuse=sum(e["type"] == "reuse" for e in events),
                fallback=sum(e["type"] == "fallback" for e in events),
                reviewed=sum(e["type"] == "review_done" for e in events),
                expected_reviews=sum(e["type"] == "job_final" for e in events),
                **{key:pct(e["stages"].get(key) for e in calls)
                   for key in ("encoder_ms", "predict_ms", "decode_ms", "timestamps_ms")})


def assess(key, row, base, meta):
    if row["issues"] or row["first"] is None or row["settled"] is None:
        return "Check failures"
    if METHODS[key].get("review") and row["reviewed"] < row["expected_reviews"]:
        return "Missed reviews"
    if row["lateness"] > 150:
        return "Rerun under less load"
    if meta.get("interviews") and not meta.get("reviewed"):
        return "Review draft text"
    if key == "control":
        return "Reference"
    if not base or base["issues"] or base["lateness"] > 150 or not base["first"]:
        return "Need a clean reference"
    if row["wer"] > base["wer"]:
        return "More errors"
    for group, value in row["by_group"].items():
        if value > base["by_group"].get(group, value):
            return "Review " + group
    if row["misses"] > base["misses"] or row["initial"] > base["initial"] + 2:
        return "Review live text"
    if row["first"] >= base["first"] or row["p95"] > base["p95"] or row["settled"] > base["settled"] + 200:
        return "No clear speed gain"
    if base["lag"] is not None and (row["lag"] is None or row["aligned"] < base["aligned"] * .98
                                   or row["lag"] >= base["lag"] or row["lag95"] > base["lag95"]):
        return "Review word lag"
    if meta["suite"] in ("quick", "smoke") or meta["repeat"] < 2:
        return "Confirm on longer runs"
    return "Try live"


def fmt(value, decimals=0):
    return "n/a" if value is None else f"{value:.{decimals}f}"


def write(folder, meta, runs):
    successful = defaultdict(list)
    for r in runs:
        if r["status"] == "ok":
            successful[r["id"]].append(r)
    rows = {key: metrics(v) for key,v in successful.items() if len(v) == meta["repeat"]}
    for key, row in rows.items():
        row["decision"] = assess(key, row, rows.get("control"), meta)
    result = dict(meta=meta, methods=METHODS, summary=rows, runs=runs)
    raw = folder/"results.json"
    raw.with_suffix(".tmp").write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf8")
    raw.with_suffix(".tmp").replace(raw)
    complete = len(runs) == meta["repeat"] * len(meta["methods"]) and all(r["status"] != "cancelled" for r in runs)
    candidates = [k for k,v in rows.items() if v["decision"] == "Try live"]
    if not complete:
        verdict = "Partial results. Run all remaining trials before choosing a method."
    elif meta.get("interviews") and not meta.get("reviewed"):
        verdict = "Compare speed and inspect the draft differences before choosing a method."
    elif candidates:
        best = min(candidates, key=lambda k: rows[k]["lag"] or rows[k]["matching"] or float("inf"))
        verdict = f"Try {METHODS[best]['name']} live. It passed the speed and accuracy checks on these clips."
    elif not rows.get("control"):
        verdict = "Run Whisper large-v3 on the same suite to compare quality."
    elif any(r["decision"] == "Confirm on longer runs" for r in rows.values()):
        verdict = "Repeat the best candidates and the reference twice on the full suite."
    else:
        verdict = "Keep the reference for now. Inspect the errors and timing below before switching."
    chunks = ["""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Sunno Beta comparison</title><style>
:root{color-scheme:light dark;--accent:light-dark(#006957,#53d5b6)}
body{font:15px/1.5 "Segoe UI",system-ui;margin:4vw auto;max-width:1250px;padding:0 20px}
h1,h2,h3{letter-spacing:-.025em;line-height:1.2}h2{margin-top:2em}
p{max-width:74ch}strong,h1,summary{color:var(--accent)}
section{overflow-x:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{border-bottom:1px solid #8885;padding:9px;text-align:right;font-size:14px}
td:first-child,th:first-child{text-align:left}tr:hover{background:#8881}summary{cursor:pointer;padding:7px 0}details{overflow-wrap:anywhere}
</style><body><h1>Sunno Beta</h1>""",
              f"<p>{escape(meta['hardware'])} · Windows {escape(meta['os'])} · {meta['ram']} GB · {meta['version']}</p>",
              f"<p>{meta['suite'].title()} · {len(runs)} of {meta['repeat']*len(meta['methods'])} runs · {escape(meta['date'])}</p>",
              f"<h2>{escape(verdict)}</h2>"]
    def table(title, fields):
        chunks.append("<h2>"+title+"</h2><section><table><thead><tr><th>Method</th>")
        chunks.extend(f"<th>{escape(label)}</th>" for label,_,_ in fields)
        chunks.append("</tr></thead><tbody>")
        for k,v in sorted(rows.items(), key=lambda item:item[1]["first"] or float("inf")):
            chunks.append(f"<tr><td>{escape(METHODS[k]['name'])}</td>")
            for _,field,digits in fields:
                val = v["by_group"].get(field) if field not in v else v[field]
                chunks.append("<td>"+(escape(val) if isinstance(val,str) else fmt(val,digits))+"</td>")
            chunks.append("</tr>")
        chunks.append("</tbody></table></section>")

    draft = meta.get("interviews") and not meta.get("reviewed")
    if draft:
        chunks.append("<p><strong>Private interviews · draft references</strong></p><p>Whisper large-v3 drafted the text and Distil-Whisper was used for comparison. Differences from that draft are not confirmed mistakes. Listen to disputed words before trusting accuracy scores. A smaller difference may favor the model that wrote the draft. Speed measurements and timelines remain available.</p>")
    elif meta.get("interviews"):
        chunks.append("<p>Private interviews · reviewed references</p>")
    for r in runs:
        if r["status"] != "ok":
            chunks.append(f"<p><strong>{escape(METHODS[r['id']]['name'])}</strong> · {escape(r['status'])} · {escape(r['message'])}</p>")
    table("Live captions", [("First · ms","first",0),("First p95","p95",0),("Match · ms","matching",0),
          ("Word lag · ms","lag",0),("Lag p95","lag95",0),("Draft diff %" if draft else "Final WER %","wer",2),("Issues","issues",0),("Next step","decision",0)])
    chunks.append("<p>Lower is better. First is the median delay from estimated speech onset to any text. Match requires a word from the opening four. Word lag measures when correctly recognized words stay visible after their aligned end in the read clips. P95 shows the slow end of the distribution.</p>")
    table("Accuracy and revisions", [("Before review %","initial",2),("Final %","wer",2),("Edits / 100","revised",1),
        ("Opening misses","misses",0),("Words","words",0),("Aligned","aligned",0),("Reviews","reviewed",0)])
    table("Draft differences by sample group (%)" if draft else "Word error rate by sample group (%)",[(g,g,1) for g in sorted(set().union(*(v["by_group"] for v in rows.values())))])
    chunks.append("<p>WER counts substitutions, missing words and extra words per 100 reference words. Edits count withdrawn words. One conversation can move an accent score considerably. Read the examples before deciding.</p>")
    table("Responsiveness and work", [("Final · ms","last",0),("Settled p95","settled",0),("Update gap p95","gap",0),
          ("Queue p95","queue95",0),("Audio passes","work",2),("Reused","reuse",0),("Fallbacks","fallback",0),
          ("Peak MiB","memory",0),("Setup · s","setup",1)])
    table("While you listen", [("Visible by speech end %","visible",1),("One second later %","later",1),
          ("First model call · ms","call",0), ("First job · ms","submit",0)])
    chunks.append("<p>Visible counts reference words shown in order, including provisional captions. Extra words do not reduce coverage. Check the edits and final differences alongside it. Job time starts at speech onset. The model call measures inference alone.</p>")
    if any(v["power"] is not None for v in rows.values()):
        table("NVIDIA board during replay", [("Average W","power",1),("Peak W","peak_watts",0),
              ("Wh per run","energy",2),("GPU busy %","busy",0),("Peak VRAM · MiB","vram",0)])
        chunks.append("<p>Readings cover the whole board, including other GPU activity. They exclude model setup and include idle time during speech pauses.</p>")
    chunks.append("<p>Settled includes background review even if the words stayed the same. Final and settled start at the end of speech. Passes divide submitted audio by speech clip length, including padding and reviews. Peak is the worker’s highest working set. Setup includes any initial downloads.</p>")
    chunks.append("<h2>Inspect the words</h2>")
    for r in runs:
        if r["status"] != "ok":
            continue
        chunks.append(f"<details><summary>{escape(METHODS[r['id']]['name'])} · run {r['trial']}</summary>")
        for c in sorted(r["clips"],key=lambda c:(len(c["issues"]), c["errors"]), reverse=True):
            chunks.append(f"<h3>{escape(c['name'])} · {escape(c['accent'])} · {c['errors']} errors</h3>")
            if c["issues"]:
                chunks.append("<strong>"+escape(", ".join(c["issues"]))+"</strong>")
            for label,field in (("Reference","reference"),("First final","initial"),("Reviewed","final")):
                if field=="final" and c["initial"]==c["final"]:
                    continue
                chunks.append(f"<p><b>{label}</b> {escape(c[field]) or '(empty)'}</p>")
            chunks.append("<details><summary>Caption timeline</summary>")
            for e in c["events"]:
                if "text" in e:
                    chunks.append(f"<p>{e['ms_at']/1000:.2f} s · {e['type']} · {escape(e['text'])}</p>")
            chunks.append("</details>")
        chunks.append("</details>")
    if meta.get("interviews"):
        chunks = [part.replace("in the read clips", "in clips with usable word timings")
                  .replace("One conversation can move an accent score considerably.", "Inspect remote speech, microphone speech and exchanges separately.")
                  .replace(" errors</h3>", " differences</h3>" if draft else " errors</h3>")
                  .replace("WER counts", "Draft difference counts" if draft else "WER counts") for part in chunks]
    chunks.append("</body></html>")
    report = folder/"Report.html"
    report.with_suffix(".tmp").write_text("".join(chunks),encoding="utf8")
    report.with_suffix(".tmp").replace(report)
    return report

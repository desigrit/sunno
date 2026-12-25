"""Draw Sunno's figures with Matplotlib 3.10.8 using only the published CSV and tables."""
import argparse
import csv
import datetime
import re
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
BG, INK, MUTED, GRID = "#faf8f5", "#302e2b", "#746d66", "#e5dfd8"
EMBER, GREEN, GREY = "#a94a32", "#3f6d60", "#e2ddd6"
WIN, MAC = "RTX 8000", "M1 Max"
DATE = "2026-12-25"
matplotlib.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "svg.fonttype": "path", "svg.hashsalt": "sunno-evaluation-2026-12",
})


def read_inputs():
    with (HERE / "interview-results.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    results = {p: {r["method"]: r for r in rows if r["platform"] == p} for p in (WIN, MAC)}
    assert len(results[WIN]) == 17 and len(results[MAC]) == 15 and len(rows) == 32
    lines = (HERE / "README.md").read_text(encoding="utf-8").splitlines()

    def table(prefix):
        start = next(i for i, line in enumerate(lines) if line.startswith(prefix))
        data = []
        for line in lines[start + 2:]:
            if not line.startswith("|"):
                break
            data.append([s.strip() for s in line.strip("|").split("|")])
        return data

    return (results, table("| Model | Parameters"), table("| Model | Windows CPU"),
            table("| Snapdragon X Elite"))


def integer(value):
    return f"{Decimal(str(value)).quantize(Decimal('1'), rounding=ROUND_HALF_UP):,}"


def heading(height, title, subtitle):
    """Keep the same point sizes and margins on short and long figures."""
    fig = plt.figure(figsize=(13, height / 72))
    label(fig, .045, 24, "SUNNO  /  MODEL EVALUATION", 10, EMBER, True)
    published = datetime.date.fromisoformat(DATE)
    label(fig, .955, 24, published.strftime("%d %b %Y").upper(), 10, MUTED, align="right")
    label(fig, .045, 56, title, 24, INK, True)
    label(fig, .045, 79, subtitle, 11.5, MUTED)
    return fig


def label(fig, x, y, s, size=11, color=INK, bold=False, align="left"):
    fig.text(x, 1-y/fig.bbox_inches.height/72, s, fontsize=size, color=color,
             weight="bold" if bold else "normal", ha=align)


def axis(fig, x, width, top, bottom, limit, ticks):
    h = fig.bbox_inches.height * 72
    ax = fig.add_axes([x, 1 - bottom/h, width, (bottom-top)/h])
    ax.set_xlim(0, limit)
    ax.set_ylim(bottom, top)
    ax.set_xticks(ticks)
    ax.set_yticks([])
    ax.tick_params(axis="both", length=0, pad=7)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color=GRID, linewidth=.7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax


def key(fig, left, top, first, second):
    symbols = [
        Line2D([], [], marker="o", color="none", markerfacecolor=BG,
               markeredgecolor=INK, label=first, markersize=7),
        Line2D([], [], marker="o", color="none", markerfacecolor=EMBER,
               markeredgecolor=EMBER, label=second, markersize=7)
    ]
    fig.legend(handles=symbols, loc="lower left",
               bbox_to_anchor=(left-.015, 1 - top / (fig.bbox_inches.height*72)),
               frameon=False, ncol=2, fontsize=10, handletextpad=.5, columnspacing=1.8)


def pair(ax, a, b, y):
    ax.plot([a, b], [y, y], color=EMBER, lw=2.2, alpha=.48, zorder=2)
    # Keep both markers visible for near-identical times without moving their centers.
    distance = abs(a-b) * ax.get_position().width * 936 / ax.get_xlim()[1]
    close = distance < 4
    ax.scatter([a], [y], s=106 if close else 76, facecolor=BG, edgecolor=INK, linewidth=1.5, zorder=4)
    ax.scatter([b], [y], s=40 if close else 76, facecolor=EMBER, edgecolor=BG, linewidth=.6, zorder=5)


def comparison(results):
    methods = [
        ("Whisper large-v3", "Full-phrase decoding"),
        ("Whisper large-v3 / rolling", "Reuse matching text across updates"),
        ("Whisper Turbo", "Shorter decoder"),
        ("Zipformer", "CPU streaming"),
        ("Nemotron Live", "560 ms chunks"),
        ("Parakeet Live", "160 ms chunks"),
        ("Zipformer + Whisper", "CPU streaming / large-v3 review"),
        ("Nemotron + Whisper", "560 ms chunks / large-v3 review"),
        ("Parakeet + Whisper", "160 ms chunks / large-v3 review"),
        ("Parakeet + TDT", "160 ms chunks / Parakeet TDT review"),
    ]
    assert {m for m, _ in methods} == set(results[WIN]) & set(results[MAC])
    fig = heading(758, "Median word latency on Windows and macOS",
                  "Ten speech recognition methods on the same 18 English interview excerpts.")
    ax = axis(fig, .34, .43, 137, 665, 6000, range(0, 6001, 1000))
    ax.set_xlabel("Median word latency (milliseconds)", labelpad=10)
    key(fig, .34, 124, "Windows / RTX 8000", "macOS / M1 Max")
    label(fig, .814, 123, "WINDOWS  →  MAC", 9, MUTED, True)
    for i, (method, context) in enumerate(methods):
        y = 165 + 52*i
        a, b = (results[p][method] for p in (WIN, MAC))
        t0, t1 = (float(r["word_lag_p50_ms"]) for r in (a, b))
        pair(ax, t0, t1, y)
        label(fig, .045, y-4, method, 13, INK, True)
        label(fig, .045, y+12, context, 10, MUTED)
        label(fig, .814, y-4, f"{integer(t0)}  →  {integer(t1)} ms", 12)
        label(fig, .814, y+12, f"{a['matched_out_of_101']}  →  {b['matched_out_of_101']} words", 10, MUTED)
    label(fig, .045, 733, "Word counts show matches out of 101 timed words. Only matched words contribute to the median.", 10, MUTED)
    return fig


def save(fig, name, png=False):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text():
            continue
        b = t.get_window_extent(renderer)
        if b.width and b.height:
            assert b.x0 >= -1 and b.y0 >= -1 and b.x1 <= fig.bbox.width+1 and b.y1 <= fig.bbox.height+1, t.get_text()
            for old, message in boxes:
                assert not b.overlaps(old), (message, t.get_text())
            boxes.append((b, t.get_text()))
    title = fig.texts[2].get_text()
    svg = HERE / f"{name}.svg"
    fig.savefig(svg, metadata={"Title": title, "Date": DATE, "Creator": "Sunno"})
    markup = svg.read_text(encoding="utf-8")
    markup = re.sub(r"<!DOCTYPE[^>]*>\s*|<metadata>.*?</metadata>\s*", "", markup, flags=re.S)
    markup = "\n".join(line.rstrip() for line in markup.splitlines()) + "\n"
    svg.write_text(markup, encoding="utf-8", newline="\n")
    if png:
        fig.savefig(HERE / f"{name}.png", dpi=220, metadata={"Title": title, "Software": "Sunno"})
    plt.close(fig)


def full_results(data, platform):
    windows = platform == WIN
    rows = sorted(data[platform].values(), key=lambda r: float(r["word_lag_p50_ms"]))
    system, chip = ("Windows", "Quadro RTX 8000") if windows else ("macOS", "Apple M1 Max")
    bottom = 140 + 39*len(rows)
    height = bottom + 119
    fig = heading(height, f"Word latency on {system}",
                  f"{chip}  ·  {len(rows)} methods  ·  18 English interview excerpts")
    limit, step = (1100, 200) if windows else (7200, 1500)
    timing = axis(fig, .34, .265, 140, bottom, limit, range(0, limit+1, step))
    timing.set_xlabel("Median word latency (ms)", fontsize=10, labelpad=8)
    counts = axis(fig, .785, .17, 140, bottom, 101, [])
    label(fig, .34, 124, "MEDIAN LATENCY", 9, MUTED, True)
    label(fig, .652, 124, "P95 (MS)", 9, MUTED, True, "right")
    label(fig, .75, 124, "EDITS / 100", 9, MUTED, True, "right")
    label(fig, .785, 124, "MATCHED WORDS / 101", 9, MUTED, True)
    for i, row in enumerate(rows):
        y = 159 + 39*i
        lag = float(row["word_lag_p50_ms"])
        matched = int(row["matched_out_of_101"])
        name = row["method"]
        if any(int(row[k]) for k in ("expired_reviews", "empty_reviews", "missing_finals")):
            name += " *"
        label(fig, .045, y-2, name, 11.5, INK, True)
        label(fig, .045, y+11, f"First caption  /  {integer(row['first_text_p50_ms'])} ms", 10, MUTED)
        timing.barh(y, lag, height=12, color=EMBER, alpha=.88)
        timing.text(lag+.018*limit, y, integer(lag), fontsize=10, va="center")
        label(fig, .652, y+4, integer(row["word_lag_p95_ms"]), 11, align="right")
        label(fig, .75, y+4, f"{float(row['withdrawn_per_100']):.1f}", 11, align="right")
        counts.barh(y, 101, height=14, color=GREY)
        counts.barh(y, matched, height=14, color=GREEN)
        counts.text(matched/2, y, str(matched), color="white", weight="bold",
                    fontsize=9, va="center", ha="center")
    fig.legend(handles=[Patch(facecolor=GREEN, label="Matched"), Patch(facecolor=GREY, label="Unmatched")],
               loc="upper right", bbox_to_anchor=(.967, 1-(bottom+5)/height),
               ncol=2, frameon=False, fontsize=9, handlelength=1, handletextpad=.45, columnspacing=1.3)
    label(fig, .045, bottom+76,
          "First caption is the median delay from speech onset. Edits count withdrawn words per 100 reference words.", 10, MUTED)
    note = ("* Each marked pairing had one empty review. Sunno kept the live caption." if windows else
            "* Parakeet Live missed one final caption. Each marked pairing had two review timeouts.")
    label(fig, .045, bottom+94, note, 10, MUTED)
    return fig


def guide(models):
    fig = heading(867, "Speech model compatibility",
                  "Model parameters, supported languages and approximate download sizes.")
    size = axis(fig, .36, .32, 138, 742, 4050, [0, 1000, 2000, 3000])
    size.set_xlabel("Model download (MB)", fontsize=10, labelpad=8)
    builds = axis(fig, .73, .225, 138, 742, 3, [])
    label(fig, .36, 124, "DOWNLOAD SIZE", 9, MUTED, True)
    targets = ["Windows x64", "Windows ARM64", "Mac"]
    for j, platform in enumerate(["WIN X64", "WIN ARM64", "MAC"]):
        label(fig, .73+.075*(j+.5), 124, platform, 9, MUTED, True, "center")
    assert len(models) == 15
    for i, (name, params, download, languages, platforms) in enumerate(models):
        y = 156 + 38*i + 15*(i >= 7) + 15*(i >= 12)
        label(fig, .045, y-2, name, 11.5, INK, True)
        label(fig, .045, y+12, "  /  ".join(v for v in (params, languages) if v), 10, MUTED)
        if download.endswith("managed"):
            size.text(10, y, download, fontsize=10, color=MUTED, va="center")
        else:
            amount, unit = download.split()[-2:]
            mb = float(amount) * (1000 if unit == "GB" else 1)
            size.barh(y, mb, height=12, color=EMBER, alpha=.88)
            size.text(mb+60, y, download.replace("Apple Speech + ", "+ "), fontsize=10, va="center")
        for j, target in enumerate(targets):
            available = target in platforms.split(", ")
            builds.barh(y, .89, left=j+.055, height=15, color=GREEN if available else GREY)
            if available:
                builds.text(j+.5, y, "✓", fontsize=11, weight="bold", color="white", ha="center", va="center")
    label(fig, .045, 811, "Apple Speech requires macOS 26 or later. Apple Speech + Whisper adds the large-v3 download.", 10, MUTED)
    label(fig, .045, 833, "Moonshine and Windows AI Speech are experimental. Windows AI Speech requires a supported PC and a non-Store build.", 10, MUTED)
    return fig


def decode(rows, arm_rows):
    fig = heading(795, "Whisper decode time per pass",
                  "Single-pass measurements. Each platform used its own test clips and settings.")
    ax = axis(fig, .34, .43, 136, 680, 5000, range(0, 5001, 1000))
    ax.set_xlabel("Time per decode (milliseconds)", labelpad=10)
    key(fig, .34, 125, "First configuration", "Second configuration")
    label(fig, .814, 123, "DECODE TIME", 9, MUTED, True)
    entries = []
    for index, context in [(1, "Windows / i9-14900K → RTX 8000"), (3, "M1 Max / CPU → WhisperKit")]:
        for row in rows:
            if row[index] == "No data":
                continue
            times = [int(s.removesuffix(" ms").replace(",", "")) for s in row[index:index+2]]
            entries.append((row[0], context, *times))

    for model, balanced, performance in arm_rows:
        entries.append((model, "X Elite / Balanced → Best Performance",
                        int(balanced.removesuffix(" ms")), int(performance.removesuffix(" ms"))))
    assert len(entries) == 11
    for i, (model, context, a, b) in enumerate(entries):
        y = 158 + i*45 + 24*(i >= 5) + 24*(i >= 9)
        pair(ax, a, b, y)
        label(fig, .045, y-4, model, 12.5, INK, True)
        label(fig, .045, y+12, context, 10, MUTED)
        label(fig, .814, y+3, f"{a:,}  →  {b:,} ms", 12)
    label(fig, .045, 746, "The Core i9 time for Whisper base is an estimate. The Snapdragon X Elite measurements compare CPU power modes.", 10, MUTED)
    label(fig, .045, 767, "Each result covers a single decode. The interview benchmark measures the delay until words remain in the captions.", 10, MUTED)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--png", action="store_true", help="Also export 220 dpi PNG files.")
    png = parser.parse_args().png
    data, models, decodes, arm_rows = read_inputs()
    save(comparison(data), "interview-comparison", png)
    save(full_results(data, WIN), "windows-runs", png)
    save(full_results(data, MAC), "mac-runs", png)
    save(guide(models), "model-guide", png)
    save(decode(decodes, arm_rows), "whisper-decode", png)

if __name__ == "__main__":
    main()

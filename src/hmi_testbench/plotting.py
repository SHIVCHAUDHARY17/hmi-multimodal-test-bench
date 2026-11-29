"""Per-scenario timeline plot and campaign latency histogram."""

from pathlib import Path

import matplotlib
import numpy as np
import soundfile as sf
from matplotlib.figure import Figure

from hmi_testbench.runner import ScenarioOutcome

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SERIES = {"symbol": "#257de0", "text": "#f47230", "chime": "#00b894"}
VERDICT = {"PASS": "#008a17", "FAIL": "#dc3c3d", "ERROR": "#dc3c3d"}

STYLE = {
    "font.size": 9,
    "text.color": TEXT,
    "axes.labelcolor": TEXT_2,
    "axes.edgecolor": GRID,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "axes.spines.top": False,
    "axes.spines.right": False,
}


def _lane(ax, y, events, color, truth):
    """Detected events as filled bars, ground truth as a thin outline above them."""
    if truth is not None:
        ax.broken_barh([(truth[0], truth[1] - truth[0])], (y + 0.28, 0.14), facecolor="none", edgecolor=TEXT_2, lw=1)
    for e in events:
        ax.broken_barh([(e.onset_s, e.offset_s - e.onset_s)], (y - 0.22, 0.44), facecolor=color, edgecolor="white", lw=2)
        ax.text(e.offset_s + 0.04, y, e.label, va="center", fontsize=8, color=TEXT)


def plot_timeline(outcome: ScenarioOutcome, out_path: Path) -> Path:
    with matplotlib.rc_context(STYLE):
        return _plot_timeline(outcome, out_path)


def _plot_timeline(outcome: ScenarioOutcome, out_path: Path) -> Path:
    truth = outcome.truth
    y, sr = sf.read(outcome.files.audio)
    t = outcome.clock.audio_to_video(np.arange(len(y)) / sr)  # audio drawn on the video timeline
    acoustic, visual = outcome.acoustic, outcome.visual

    fig = Figure(figsize=(10, 6.2), layout="constrained")
    ax_w, ax_s, ax_e = fig.subplots(3, 1, sharex=True, gridspec_kw={"height_ratios": [1, 1.4, 1.3]})
    title = f"{outcome.scenario_id} · stimulus {truth['stimulus']} · injected fault: {truth['fault']}"
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.text(0.99, 0.985, outcome.verdict, ha="right", va="top", fontsize=11, weight="bold",
             color=VERDICT.get(outcome.verdict, TEXT_2))

    ax_w.plot(t, y, color=TEXT_2, lw=0.6)
    ax_w.set_ylabel("waveform")
    ax_w.set_yticks([])
    for e in outcome.chime_events:
        ax_w.axvspan(e.onset_s, e.offset_s, color=SERIES["chime"], alpha=0.18, lw=0)

    ax_s.pcolormesh(outcome.clock.audio_to_video(acoustic.times), acoustic.freqs, acoustic.spectrogram_db, cmap="Blues", vmin=-55, vmax=0, shading="auto")
    ax_s.set_ylim(0, 3500)
    ax_s.set_ylabel("spectrogram [Hz]")
    for p in acoustic.pulses:
        ax_s.plot(outcome.clock.audio_to_video([p.onset_s, p.offset_s]), [p.freq_hz, p.freq_hz], color=SERIES["chime"], lw=2, solid_capstyle="round")

    lanes = [
        ("symbol", visual.symbol_events, truth["symbol"]["label"] and (truth["symbol"]["onset_s"], truth["symbol"]["offset_s"])),
        ("text", visual.text_events, (truth["text"]["onset_s"], truth["text"]["offset_s"])),
        ("chime", outcome.chime_events, None),
    ]
    for row, (kind, events, gt) in enumerate(lanes):
        _lane(ax_e, 2 - row, events, SERIES[kind], gt or None)
    if truth["chime"]["onset_s"] is not None:
        ax_e.plot([truth["chime"]["onset_s"]] * 2, [-0.45, 0.45], color=TEXT_2, lw=1, ls=":")
    ax_e.set_yticks([2, 1, 0], ["symbol", "message", "chime"])
    ax_e.set_ylim(-0.8, 2.75)
    ax_e.set_xlabel("time [s]   (filled = detected, outline/dotted = ground truth)")
    ax_e.grid(axis="x", color=GRID, lw=0.8)

    for result in outcome.results:
        if result.latency_ms is None:
            continue
        sym = next(e for e in visual.symbol_events if e.label == result.requirement.symbol)
        chime_t = sym.onset_s + result.latency_ms / 1000
        ax_e.annotate("", xy=(chime_t, -0.6), xytext=(sym.onset_s, -0.6),
                      arrowprops={"arrowstyle": "<->", "color": TEXT, "lw": 1})
        ok = abs(result.latency_ms) <= result.requirement.max_latency_ms
        ax_e.text(max(chime_t, sym.onset_s) + 0.05, -0.6,
                  f"latency {result.latency_ms:.0f} ms ({'≤' if ok else '>'} {result.requirement.max_latency_ms:.0f} ms)",
                  va="center", fontsize=8, color=TEXT)
        for ax in (ax_w, ax_s):
            ax.axvline(sym.onset_s, color=SERIES["symbol"], lw=1)

    ax_e.set_xlim(0, truth["duration_s"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110, facecolor="white")
    return out_path


def plot_latency_histogram(latencies_ms: dict[str, list[float]], limit_ms: float, out_path: Path) -> Path:
    """Measured latency distribution per group (e.g. nominal vs delayed scenarios)."""
    with matplotlib.rc_context(STYLE):
        fig = Figure(figsize=(8, 3.2), layout="constrained")
        ax = fig.subplots()
        _draw_histogram(ax, latencies_ms, limit_ms)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=110, facecolor="white")
    return out_path


def _draw_histogram(ax, latencies_ms: dict[str, list[float]], limit_ms: float) -> None:
    values = [v for group in latencies_ms.values() for v in group]
    bins = np.arange(min(values + [0]) // 25 * 25, max(values + [limit_ms]) + 50, 25)
    colors = ["#257de0", "#f47230"]
    for (label, group), color in zip(latencies_ms.items(), colors):
        ax.hist(group, bins=bins, color=color, label=f"{label} (n={len(group)})", edgecolor="white", lw=1)
    ax.axvline(limit_ms, color=TEXT, lw=1, ls="--")
    ax.text(limit_ms + 5, ax.get_ylim()[1] * 0.92, f"limit {limit_ms:.0f} ms", fontsize=8, color=TEXT)
    ax.set_xlabel("measured chime latency after symbol onset [ms]")
    ax.set_ylabel("scenarios")
    ax.legend(frameon=False)
    ax.grid(axis="y", color=GRID, lw=0.8)


def plot_curves(
    x: list[float],
    series: dict[str, list[float]],
    *,
    xlabel: str,
    ylabel: str,
    out_path: Path,
    xticks: list[str] | None = None,
) -> Path:
    """Line chart of a few named series over a shared x axis (benchmark sweeps)."""
    with matplotlib.rc_context(STYLE):
        fig = Figure(figsize=(7.5, 3.6), layout="constrained")
        ax = fig.subplots()
        palette = ["#257de0", "#f47230", "#00b894", "#f2a600"]
        for (label, values), color in zip(series.items(), palette):
            ax.plot(x, values, color=color, lw=2, marker="o", ms=6, label=label)
            ax.annotate(label, (x[-1], values[-1]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8, color=TEXT)
        if xticks:
            ax.set_xticks(x, xticks)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_ylim(-3, 103)
        ax.grid(color=GRID, lw=0.8)
        ax.legend(frameon=False, loc="lower left")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=110, facecolor="white")
    return out_path

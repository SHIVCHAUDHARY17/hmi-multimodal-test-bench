"""Campaign metrics and Markdown/HTML report generation."""

import html
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hmi_testbench.data_gen import FAULTS
from hmi_testbench.plotting import plot_latency_histogram
from hmi_testbench.requirements import Requirement
from hmi_testbench.runner import ScenarioOutcome
from hmi_testbench.visual import normalize_text

ENDURANCE_BLOCK = 24


@dataclass(frozen=True)
class Table:
    headers: list[str]
    rows: list[list[str]]


@dataclass(frozen=True)
class Image:
    path: str  # relative to the report directory
    alt: str


@dataclass(frozen=True)
class Section:
    title: str
    intro: str
    blocks: list


def _pct(num: int, den: int) -> str:
    return f"{100 * num / den:.1f} % ({num}/{den})" if den else "n/a"


def _stats(values: list[float]) -> dict[str, float]:
    a = np.asarray(values, float)
    if a.size == 0:
        return {"n": 0}
    return {
        "n": int(a.size),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "p95": float(np.percentile(a, 95)),
        "min": float(a.min()),
        "max": float(a.max()),
    }


def compute_metrics(outcomes: list[ScenarioOutcome]) -> dict:
    """Detection accuracy against ground truth plus verdict quality."""
    ok = [o for o in outcomes if o.error is None]
    m: dict = {
        "scenarios": len(outcomes),
        "errors": len(outcomes) - len(ok),
        "verdict_correct": sum(o.verdict_correct for o in outcomes),
        "diagnosis_correct": sum(o.diagnosis_correct for o in outcomes),
        "false_pass": sum(o.verdict == "PASS" and o.truth["expected_verdict"] == "FAIL" for o in outcomes),
        "false_fail": sum(o.verdict == "FAIL" and o.truth["expected_verdict"] == "PASS" for o in outcomes),
    }

    sym_shown = [o for o in ok if o.truth["symbol"]["label"]]
    sym_hidden = [o for o in ok if not o.truth["symbol"]["label"]]
    sym_correct = [o for o in sym_shown if [e.label for e in o.visual.symbol_events] == [o.truth["symbol"]["label"]]]
    m["symbol_correct"], m["symbol_shown"] = len(sym_correct), len(sym_shown)
    m["symbol_rejected"], m["symbol_hidden"] = sum(not o.visual.symbol_events for o in sym_hidden), len(sym_hidden)
    m["symbol_onset_err_ms"] = _stats(
        [abs(o.visual.symbol_events[0].onset_s - o.truth["symbol"]["onset_s"]) * 1000 for o in sym_correct]
    )

    def ocr_exact(o):
        texts = o.visual.text_events
        return len(texts) == 1 and normalize_text(texts[0].label) == normalize_text(o.truth["text"]["content"])

    m["ocr_exact"], m["ocr_total"] = sum(ocr_exact(o) for o in ok), len(ok)
    m["ocr_calls_per_scenario"] = float(np.mean([o.visual.ocr_calls for o in ok])) if ok else 0.0

    played = [o for o in ok if o.truth["chime"]["type"]]
    silent = [o for o in ok if not o.truth["chime"]["type"]]
    chime_correct = [o for o in played if [e.label for e in o.chime_events] == [o.truth["chime"]["type"]]]
    m["chime_correct"], m["chime_played"] = len(chime_correct), len(played)
    m["chime_rejected"], m["chime_silent"] = sum(not o.chime_events for o in silent), len(silent)
    m["chime_onset_err_ms"] = _stats(
        [abs(o.chime_events[0].onset_s - o.truth["chime"]["onset_s"]) * 1000 for o in chime_correct]
    )

    lat_err, nominal, delayed = [], [], []
    for o in ok:
        for r in o.results:
            if r.latency_ms is None:
                continue
            (delayed if o.truth["fault"] == "delayed_chime" else nominal).append(r.latency_ms)
            if o.truth["latency_ms"] is not None:
                lat_err.append(abs(r.latency_ms - o.truth["latency_ms"]))
    m["latency_err_ms"] = _stats(lat_err)
    calibrated = [o for o in ok if o.calibrated]
    m["clock_offset_err_ms"] = _stats([abs(o.clock.offset_s * 1000 - o.truth["clock"]["offset_ms"]) for o in calibrated])
    m["clock_drift_err_ppm"] = _stats([abs(o.clock.drift_ppm - o.truth["clock"]["drift_ppm"]) for o in calibrated])
    m["latency_nominal_ms"], m["latency_delayed_ms"] = _stats(nominal), _stats(delayed)
    m["latency_values"] = {"without delay fault": nominal, "delayed_chime fault": delayed}
    m["runtime_s"] = _stats([o.runtime_s for o in outcomes])
    return m


def _verdict_table(outcomes: list[ScenarioOutcome], plot_dir: str | None) -> Table:
    rows = []
    for o in outcomes:
        ids = ", ".join(r.requirement.id for r in o.results) or "-"
        lat = next((f"{r.latency_ms:.0f}" for r in o.results if r.latency_ms is not None), "-")
        reason = o.error.strip().splitlines()[-1] if o.error else "; ".join(r.reason for r in o.results) or "-"
        sid = f"[{o.scenario_id}]({plot_dir}/{o.scenario_id}.png)" if plot_dir else o.scenario_id
        mark = "yes" if o.verdict_correct else "**no**"
        rows.append([sid, o.truth["stimulus"], o.truth["fault"], ids, o.verdict, o.truth["expected_verdict"], mark, lat, reason])
    return Table(["Scenario", "Stimulus", "Injected fault", "Requirement", "Verdict", "Expected", "Correct", "Latency [ms]", "Reason"], rows)


def _coverage_table(outcomes: list[ScenarioOutcome], requirements: list[Requirement]) -> Table:
    rows = []
    for req in requirements:
        hits = [(o, r) for o in outcomes for r in o.results if r.requirement.id == req.id]
        faults = sorted({o.truth["fault"] for o, _ in hits if o.truth["fault"] != "none"}, key=FAULTS.index)
        checks = sorted({c for _, r in hits for c in r.failed_checks})
        rows.append([
            req.id,
            req.title,
            str(len(hits)),
            str(sum(r.verdict == "PASS" for _, r in hits)),
            str(sum(r.verdict == "FAIL" for _, r in hits)),
            ", ".join(faults) or "-",
            ", ".join(checks) or "-",
        ])
    return Table(["Requirement", "Title", "Scenarios", "PASS", "FAIL", "Faults exercised", "Checks seen failing"], rows)


def _fault_table(outcomes: list[ScenarioOutcome]) -> Table:
    rows = []
    for fault in FAULTS:
        group = [o for o in outcomes if o.truth["fault"] == fault]
        if not group:
            continue
        expected = ", ".join(group[0].truth["expected_failed_checks"]) or "-"
        rows.append([
            fault,
            str(len(group)),
            group[0].truth["expected_verdict"],
            expected,
            _pct(sum(o.verdict_correct for o in group), len(group)),
            _pct(sum(o.diagnosis_correct for o in group), len(group)),
        ])
    return Table(["Injected fault", "Scenarios", "Expected verdict", "Expected failing checks", "Correct verdict", "Correct diagnosis"], rows)


def _fmt_stats(s: dict, unit: str = "ms") -> list[str]:
    if not s.get("n"):
        return ["0", "-", "-", "-", "-"]
    return [str(s["n"]), f"{s['mean']:.1f} {unit}", f"{s['median']:.1f} {unit}", f"{s['p95']:.1f} {unit}", f"{s['max']:.1f} {unit}"]


def _endurance_table(outcomes: list[ScenarioOutcome]) -> Table:
    rows = []
    for start in range(0, len(outcomes), ENDURANCE_BLOCK):
        block = outcomes[start : start + ENDURANCE_BLOCK]
        rows.append([
            f"{block[0].scenario_id}-{block[-1].scenario_id}",
            str(len(block)),
            _pct(sum(o.verdict_correct for o in block), len(block)),
            _pct(sum(o.diagnosis_correct for o in block), len(block)),
            str(sum(o.error is not None for o in block)),
            f"{np.mean([o.runtime_s for o in block]):.2f} s",
        ])
    return Table(["Block", "Scenarios", "Correct verdict", "Correct diagnosis", "Errors", "Mean analysis time"], rows)


def build_sections(
    outcomes: list[ScenarioOutcome],
    requirements: list[Requirement],
    metrics: dict,
    *,
    settings: dict[str, str],
    wall_time_s: float,
    plot_dir: str | None,
    histogram: str | None,
) -> list[Section]:
    m = metrics
    n = m["scenarios"]
    summary = Table(["Metric", "Value"], [
        ["Scenarios", str(n)],
        *([k, v] for k, v in settings.items()),
        ["Verdict agreement with ground truth", _pct(m["verdict_correct"], n)],
        ["Diagnosis agreement (exact set of failing checks)", _pct(m["diagnosis_correct"], n)],
        ["Missed faults (false PASS)", str(m["false_pass"])],
        ["False alarms (false FAIL)", str(m["false_fail"])],
        ["Scenarios aborted with an error", str(m["errors"])],
        ["Total wall time (generation + analysis)", f"{wall_time_s:.1f} s"],
    ])
    accuracy = Table(["Detector", "Accuracy", "Timing error (mean / max)"], [
        ["Symbol recognition (symbol shown)", _pct(m["symbol_correct"], m["symbol_shown"]),
         f"{m['symbol_onset_err_ms'].get('mean', 0):.1f} / {m['symbol_onset_err_ms'].get('max', 0):.1f} ms"],
        ["Symbol correctly absent (missing_symbol)", _pct(m["symbol_rejected"], m["symbol_hidden"]), "-"],
        ["OCR exact message (umlaut-folded)", _pct(m["ocr_exact"], m["ocr_total"]),
         f"{m['ocr_calls_per_scenario']:.1f} OCR calls / scenario"],
        ["Chime classification (chime played)", _pct(m["chime_correct"], m["chime_played"]),
         f"{m['chime_onset_err_ms'].get('mean', 0):.1f} / {m['chime_onset_err_ms'].get('max', 0):.1f} ms"],
        ["Chime correctly absent (missing_chime)", _pct(m["chime_rejected"], m["chime_silent"]), "-"],
        ["Measured vs true latency", "-",
         f"{m['latency_err_ms'].get('mean', 0):.1f} / {m['latency_err_ms'].get('max', 0):.1f} ms"],
    ])
    if m["clock_offset_err_ms"]["n"]:
        accuracy.rows.append(["A/V clock offset estimate", "-", "{mean:.2f} / {max:.2f} ms".format(**m["clock_offset_err_ms"])])
        accuracy.rows.append(["A/V clock drift estimate", "-", "{mean:.0f} / {max:.0f} ppm".format(**m["clock_drift_err_ppm"])])
    latency = Table(["Group", "n", "Mean", "Median", "P95", "Max"], [
        ["Without delay fault", *_fmt_stats(m["latency_nominal_ms"])],
        ["delayed_chime fault", *_fmt_stats(m["latency_delayed_ms"])],
        ["Per-scenario analysis time", *_fmt_stats(m["runtime_s"], "s")],
    ])
    latency_blocks: list = [latency]
    if histogram:
        latency_blocks.append(Image(histogram, "Measured latency distribution"))
    return [
        Section("Summary", "Each scenario applies one warning stimulus; the requirements triggered by it are "
                "evaluated from camera and microphone data only and compared to the generator's ground truth.", [summary]),
        Section("Fault detection", "Every injected fault must produce FAIL with exactly the expected failing checks.",
                [_fault_table(outcomes)]),
        Section("Requirement coverage", "", [_coverage_table(outcomes, requirements)]),
        Section("Detection accuracy", "Detector output compared to ground truth.", [accuracy]),
        Section("Latency", "Chime onset minus symbol onset as measured by the bench.", latency_blocks),
        Section("Endurance run", f"Results per block of {ENDURANCE_BLOCK} scenarios (each block covers the full "
                "warning x fault matrix with randomised timing, latency, symbol geometry and noise).",
                [_endurance_table(outcomes)]),
        Section("Verdicts", "", [_verdict_table(outcomes, plot_dir)]),
    ]


def render_markdown(title: str, sections: list[Section]) -> str:
    def cell(s: str) -> str:
        return s.replace("|", "\\|").replace("\n", " ")

    out = [f"# {title}", ""]
    for sec in sections:
        out += [f"## {sec.title}", ""]
        if sec.intro:
            out += [sec.intro, ""]
        for block in sec.blocks:
            if isinstance(block, Table):
                out.append("| " + " | ".join(block.headers) + " |")
                out.append("|" + "---|" * len(block.headers))
                out += ["| " + " | ".join(cell(c) for c in row) + " |" for row in block.rows]
            else:
                out.append(f"![{block.alt}]({block.path})")
            out.append("")
    return "\n".join(out)


_CSS = """
body{font-family:system-ui,sans-serif;color:#191919;margin:2rem auto;max-width:1200px;padding:0 1rem}
table{border-collapse:collapse;margin:.5rem 0 1.5rem;font-size:.85rem}
th,td{border-bottom:1px solid #e6e6e6;padding:.35rem .6rem;text-align:left;vertical-align:top}
th{color:#666;font-weight:600}
.PASS{color:#006c10;font-weight:600}.FAIL,.ERROR{color:#c22d2e;font-weight:600}
img{max-width:100%}
"""


def render_html(title: str, sections: list[Section]) -> str:
    def cell(c: str) -> str:
        if c.startswith("[") and "](" in c:  # markdown link to a plot
            label, href = c[1:-1].split("](")
            return f'<a href="{html.escape(href)}">{html.escape(label)}</a>'
        text = html.escape(c.replace("**", ""))
        return f'<span class="{c}">{text}</span>' if c in ("PASS", "FAIL", "ERROR") else text

    out = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>{html.escape(title)}</title>",
           f"<style>{_CSS}</style></head><body><h1>{html.escape(title)}</h1>"]
    for sec in sections:
        out.append(f"<h2>{html.escape(sec.title)}</h2>")
        if sec.intro:
            out.append(f"<p>{html.escape(sec.intro)}</p>")
        for block in sec.blocks:
            if isinstance(block, Table):
                out.append("<table><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in block.headers) + "</tr>")
                out += ["<tr>" + "".join(f"<td>{cell(c)}</td>" for c in row) + "</tr>" for row in block.rows]
                out.append("</table>")
            else:
                out.append(f'<img src="{html.escape(block.path)}" alt="{html.escape(block.alt)}">')
    out.append("</body></html>")
    return "\n".join(out)


@dataclass(frozen=True)
class ReportFiles:
    markdown: Path
    html: Path


def write_report(
    outcomes: list[ScenarioOutcome],
    requirements: list[Requirement],
    report_dir: Path,
    *,
    settings: dict[str, str],
    wall_time_s: float,
    plot_dir: Path | None = None,
) -> tuple[ReportFiles, dict]:
    report_dir.mkdir(parents=True, exist_ok=True)

    def rel(p: Path | None) -> str | None:
        return None if p is None else Path(os.path.relpath(p, report_dir)).as_posix()

    metrics = compute_metrics(outcomes)
    histogram = None
    if any(metrics["latency_values"].values()):
        limit = min(r.max_latency_ms for r in requirements)
        histogram = plot_latency_histogram(metrics["latency_values"], limit, report_dir / "latency_histogram.png")
    sections = build_sections(
        outcomes, requirements, metrics, settings=settings, wall_time_s=wall_time_s, plot_dir=rel(plot_dir), histogram=rel(histogram)
    )
    title = "HMI Warning Test Bench - Test Report"
    files = ReportFiles(report_dir / "report.md", report_dir / "report.html")
    files.markdown.write_text(render_markdown(title, sections), encoding="utf-8")
    files.html.write_text(render_html(title, sections), encoding="utf-8")
    return files, metrics

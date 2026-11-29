"""Symbol recognition and OCR under camera degradation, with and without rectification."""

import json
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from hmi_testbench.data_gen import generate_scenario, random_config
from hmi_testbench.data_gen.camera import SEVERITY_LEVELS, capture, random_camera
from hmi_testbench.data_gen.display import ClusterRenderer, FrameState
from hmi_testbench.plotting import plot_curves
from hmi_testbench.report import Section, Table, render_markdown
from hmi_testbench.runner import default_visual_analyzer
from hmi_testbench.spec import WARNINGS
from hmi_testbench.visual import VisualAnalyzer, VisualResult, normalize_text, text_contains
from hmi_testbench.visual.rectify import Rectifier


@dataclass(frozen=True)
class VisualScore:
    symbol_ok: bool  # exactly one symbol event with the right label
    symbol_frames: float  # share of frames with the right per-frame label (incl. "no symbol")
    ocr_exact: bool  # exactly one message event, identical after umlaut folding
    text_check: bool  # the requirement's text check would pass


def score(result: VisualResult, truth: dict) -> VisualScore:
    sym = truth["symbol"]
    expected = [sym["label"] if sym["onset_s"] <= f.time_s < sym["offset_s"] else None for f in result.frames]
    texts = result.text_events
    content = truth["text"]["content"]
    return VisualScore(
        symbol_ok=[e.label for e in result.symbol_events] == [sym["label"]],
        symbol_frames=float(np.mean([f.symbol.label == e for f, e in zip(result.frames, expected)])),
        ocr_exact=len(texts) == 1 and normalize_text(texts[0].label) == normalize_text(content),
        text_check=any(text_contains(e.label, content) for e in texts),
    )


def run_camera_benchmark(
    data_dir: Path, per_severity: int = 12, seed: int = 21, analyzer: VisualAnalyzer | None = None
) -> dict[int, dict[str, list[VisualScore]]]:
    rectified = analyzer or default_visual_analyzer(rectify=True)
    raw = VisualAnalyzer(rectified.matcher, rectified.reader, rectify=False)
    rng = np.random.default_rng(seed)
    warnings = list(WARNINGS)
    results: dict[int, dict[str, list[VisualScore]]] = {}
    for severity in SEVERITY_LEVELS:
        results[severity] = {"raw": [], "rectified": []}
        for i in range(per_severity):
            cfg = random_config(f"cam{severity}_{i:02d}", warnings[i % len(warnings)], "none", rng)
            files = generate_scenario(replace(cfg, camera_severity=severity), data_dir)
            truth = json.loads(files.truth.read_text(encoding="utf-8"))
            results[severity]["raw"].append(score(raw.analyze(files.video), truth))
            results[severity]["rectified"].append(score(rectified.analyze(files.video), truth))
    return results


def _pct(values) -> float:
    return 100.0 * float(np.mean(list(values)))


METRICS = {
    "symbol": lambda s: s.symbol_ok,
    "symbol frames": lambda s: s.symbol_frames,
    "OCR exact": lambda s: s.ocr_exact,
    "text check": lambda s: s.text_check,
}


def save_example_views(out_path: Path, seed: int = 5) -> Path:
    """Grid: one row per severity, camera view (left) and rectified view (right)."""
    rng = np.random.default_rng(seed)
    warning = WARNINGS["brake"]
    display = ClusterRenderer().render(
        FrameState(speed_kmh=88, rpm=2400, symbol="brake", symbol_color=warning.color_bgr, text=warning.text), rng
    )
    rows = []
    for severity in SEVERITY_LEVELS:
        camera = capture(display, random_camera(severity, rng), rng)
        rectifier = Rectifier()
        rectified = rectifier(camera)
        camera = camera.copy()  # severity 0 returns the display itself; keep labels off it
        label = f"severity {severity}: camera" + ("" if rectifier.detections else " (markers not found)")
        cv2.putText(camera, label, (8, 352), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(rectified, "rectified" if rectifier.detections else "not rectified", (8, 352), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
        rows.append(np.hstack([camera, np.full((360, 8, 3), 255, np.uint8), rectified]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid = cv2.resize(np.vstack(rows), None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(out_path), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return out_path


def write_camera_report(results: dict[int, dict[str, list[VisualScore]]], out_dir: Path) -> Path:
    levels = list(results)
    table = Table(
        ["Severity", *(f"{name} ({mode})" for name in METRICS for mode in ("raw", "rectified"))],
        [[str(level), *(f"{_pct(map(fn, results[level][mode])):.0f} %" for fn in METRICS.values()
                        for mode in ("raw", "rectified"))] for level in levels],
    )
    plot = plot_curves(
        levels,
        {f"{name}, {mode}": [_pct(map(METRICS[name], results[level][mode])) for level in levels]
         for name in ("text check", "OCR exact") for mode in ("rectified", "raw")},
        xlabel="camera degradation severity",
        ylabel="scenarios with correct message [%]",
        out_path=out_dir / "camera_severity.png",
        xticks=["0 ideal", "1 mild", "2 moderate", "3 severe"],
    )
    views = save_example_views(out_dir / "camera_views.jpg")
    n = len(results[levels[0]]["raw"])
    sections = [Section(
        "Accuracy per severity",
        f"{n} scenarios per severity (all four warnings), each analysed on the raw camera image and after "
        "fiducial rectification. 'symbol frames' = per-frame symbol label accuracy; 'text check' = the "
        "requirement's text_contains check would pass.",
        [table],
    )]
    path = out_dir / "camera_severity.md"
    path.write_text(render_markdown("Camera degradation benchmark", sections) + f"\n![camera]({plot.name})\n\n![views]({views.name})\n",
                    encoding="utf-8")
    return path

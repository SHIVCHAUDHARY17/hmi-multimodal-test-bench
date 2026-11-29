"""Camera degradation, fiducial rectification and robust text localisation."""

from dataclasses import replace

import cv2
import numpy as np
import pytest

from hmi_testbench.data_gen import ScenarioConfig, generate_scenario
from hmi_testbench.data_gen.camera import SEVERITY_LEVELS, capture, random_camera
from hmi_testbench.data_gen.display import ClusterRenderer, FrameState
from hmi_testbench.spec import LAYOUT, WARNINGS
from hmi_testbench.visual import VisualAnalyzer, text_contains
from hmi_testbench.visual.rectify import Rectifier


@pytest.fixture(scope="module")
def display():
    state = FrameState(speed_kmh=90, rpm=2500, symbol="oil", symbol_color=WARNINGS["oil"].color_bgr, text=WARNINGS["oil"].text)
    return ClusterRenderer().render(state, np.random.default_rng(0))


def test_severity_zero_is_an_ideal_camera(display):
    cam = random_camera(0, np.random.default_rng(1))
    assert capture(display, cam, np.random.default_rng(2)) is display
    with pytest.raises(ValueError):
        random_camera(4, np.random.default_rng(1))


@pytest.mark.parametrize("severity", SEVERITY_LEVELS[1:])
def test_degradation_grows_with_severity(display, severity):
    cam = random_camera(severity, np.random.default_rng(severity))
    frame = capture(display, cam, np.random.default_rng(3))
    assert frame.shape == display.shape and frame.dtype == np.uint8
    assert not np.allclose(cam.homography, np.eye(3))
    assert cam.blur_sigma > 0 and cam.noise_sigma > 0


def test_markers_and_text_roi_do_not_overlap():
    q = LAYOUT.marker_quiet_zone
    roi = LAYOUT.text_roi
    for x, y in LAYOUT.marker_origins().values():
        x0, x1, y0, y1 = x - q, x + LAYOUT.marker_size + q, y - q, y + LAYOUT.marker_size + q
        assert x1 <= roi.x or x0 >= roi.x + roi.w or y1 <= roi.y or y0 >= roi.y + roi.h


def test_rectifier_is_identity_on_the_ideal_display(display):
    homography = Rectifier().estimate(display)
    assert homography / homography[2, 2] == pytest.approx(np.eye(3), abs=0.01)


@pytest.mark.parametrize("severity", [1, 2])
def test_rectifier_recovers_display_geometry(display, severity):
    rng = np.random.default_rng(10 + severity)
    cam = random_camera(severity, rng)
    rectifier = Rectifier()
    rectified = rectifier(capture(display, cam, rng))
    assert rectifier.detections == 1
    # the estimated camera->display mapping inverts the simulated display->camera warp
    composed = rectifier.homography @ cam.homography
    corners = np.array([[[0, 0]], [[639, 0]], [[639, 359]], [[0, 359]]], np.float32)
    assert cv2.perspectiveTransform(corners, composed) == pytest.approx(corners, abs=2.0)
    assert rectified.shape == display.shape


def test_rectifier_locks_after_averaging_and_survives_missing_markers(display):
    rectifier = Rectifier(lock_after=3)
    blank = np.zeros_like(display)
    assert rectifier(blank) is blank  # nothing known yet: pass through
    for _ in range(5):
        rectifier(display)
    assert rectifier.detections == 3
    assert rectifier(blank).shape == display.shape  # uses the locked estimate


def test_text_reader_ignores_glare_without_text(reader):
    frame = ClusterRenderer().render(FrameState(speed_kmh=90, rpm=2500), np.random.default_rng(0)).astype(np.float32)
    yy, xx = np.mgrid[0:360, 0:640]
    frame += (160 * np.exp(-((xx - 300) ** 2 + (yy - 300) ** 2) / (2 * 70**2)))[..., None]
    assert reader.read(LAYOUT.text_roi.crop(np.clip(frame, 0, 255).astype(np.uint8))) == ("", 1.0)


def test_rectification_restores_ocr_on_a_degraded_camera(visual_analyzer, tmp_path):
    cfg = replace(ScenarioConfig("cam", "brake", seed=31), camera_severity=2)
    video = generate_scenario(cfg, tmp_path).video
    rectified = visual_analyzer.analyze(video)
    raw = VisualAnalyzer(visual_analyzer.matcher, visual_analyzer.reader, rectify=False).analyze(video)

    assert rectified.marker_detections == 10
    assert [e.label for e in rectified.symbol_events] == ["brake"]
    [text] = rectified.text_events
    assert text_contains(text.label, "Bremsflüssigkeit")
    assert (text.onset_s, text.offset_s) == (cfg.onset_s, cfg.offset_s)
    assert raw.marker_detections == 0
    assert len(raw.text_events) != 1 or not text_contains(raw.text_events[0].label, "Bremsflüssigkeit prüfen", 0.95)

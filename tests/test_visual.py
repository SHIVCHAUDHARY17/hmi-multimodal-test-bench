import numpy as np
import pytest

from hmi_testbench.data_gen import ScenarioConfig, generate_scenario
from hmi_testbench.data_gen.display import ClusterRenderer, FrameState
from hmi_testbench.spec import LAYOUT, WARNINGS
from hmi_testbench.visual import normalize_text, text_contains, text_similarity
from hmi_testbench.visual.events import frames_to_events


@pytest.fixture(scope="module")
def renderer():
    return ClusterRenderer()


def _frame(renderer, **kwargs):
    return renderer.render(FrameState(speed_kmh=90, rpm=2500, **kwargs), np.random.default_rng(0))


def test_frames_to_events_debounces_and_times_runs():
    labels = [None, "a", "a", "a", None, "b", None, "b", "b"]
    scores = [0, 0.9, 0.8, 0.7, 0, 0.9, 0, 0.6, 0.8]
    events = frames_to_events(labels, scores, fps=10, kind="symbol", min_frames=2)
    assert [(e.label, e.onset_s, e.offset_s) for e in events] == [("a", 0.1, 0.4), ("b", 0.7, 0.9)]
    assert events[0].confidence == pytest.approx(0.8)
    with pytest.raises(ValueError):
        frames_to_events(["a"], [], fps=10, kind="symbol")


def test_normalize_and_fuzzy_text_matching():
    assert normalize_text("Bremsflüssigkeit prüfen!") == "bremsflussigkeitprufen"
    assert normalize_text("Öl ß") == "olss"
    assert text_contains("Bremsflussigkeit prufen", "Bremsflüssigkeit")
    assert text_contains("Bremsflussigkelt prufen", "Bremsflüssigkeit")  # one OCR slip tolerated
    assert not text_contains("Oldruck zu niedrig", "Bremsflüssigkeit")
    assert not text_contains("", "Bremsflüssigkeit")
    assert text_similarity("anything", "") == 1.0


@pytest.mark.parametrize("name", list(WARNINGS))
@pytest.mark.parametrize("scale", [0.85, 1.15])
def test_symbol_matcher_recognises_each_symbol(matcher, renderer, name, scale):
    frame = _frame(renderer, symbol=name, symbol_color=WARNINGS[name].color_bgr, symbol_scale=scale, symbol_offset=(10, -8))
    match = matcher.match(LAYOUT.symbol_roi.crop(frame))
    assert match.label == name
    assert match.score > 0.85


def test_symbol_matcher_rejects_empty_display(matcher, renderer):
    match = matcher.match(LAYOUT.symbol_roi.crop(_frame(renderer)))
    assert match.label is None
    assert match.score < matcher.threshold


@pytest.mark.parametrize("name", list(WARNINGS))
def test_text_reader_reads_german_messages(reader, renderer, name):
    text, score = reader.read(LAYOUT.text_roi.crop(_frame(renderer, text=WARNINGS[name].text)))
    assert text_contains(text, WARNINGS[name].text, min_ratio=0.9), text
    assert score > 0.8


def test_text_reader_returns_empty_for_blank_area(reader, renderer):
    assert reader.read(LAYOUT.text_roi.crop(_frame(renderer))) == ("", 1.0)


def test_analyzer_recovers_onset_and_offset(visual_analyzer, tmp_path):
    cfg = ScenarioConfig("v1", "battery", onset_frame=20, display_frames=48, symbol_scale=0.9, seed=11)
    result = visual_analyzer.analyze(generate_scenario(cfg, tmp_path).video)
    [symbol] = result.symbol_events
    [text] = result.text_events
    assert symbol.label == "battery"
    assert (symbol.onset_s, symbol.offset_s) == (cfg.onset_s, cfg.offset_s)
    assert text_contains(text.label, "Batterie wird nicht geladen")
    assert (text.onset_s, text.offset_s) == (cfg.onset_s, cfg.offset_s)
    assert result.ocr_calls <= 4  # OCR only re-runs when the message area changes


def test_analyzer_reports_no_symbol_when_symbol_missing(visual_analyzer, tmp_path):
    cfg = ScenarioConfig("v2", "brake", fault="missing_symbol", seed=12)
    result = visual_analyzer.analyze(generate_scenario(cfg, tmp_path).video)
    assert result.symbol_events == []
    assert len(result.text_events) == 1

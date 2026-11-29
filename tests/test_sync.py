import pytest

from hmi_testbench.events import Event
from hmi_testbench.sync import SyncPair, match_events


def _sym(onset, label="brake"):
    return Event("symbol", label, onset, onset + 2.0, 0.95)


def _chime(onset, label="double_high"):
    return Event("chime", label, onset, onset + 0.4, 0.9)


def test_latency_and_tolerance():
    pair = SyncPair(_sym(1.0), _chime(1.12))
    assert pair.latency_ms == pytest.approx(120)
    assert pair.within(200)
    assert not pair.within(100)
    assert SyncPair(_sym(1.0), _chime(0.85)).within(200)  # sound may lead slightly
    assert SyncPair(_sym(1.0), None).latency_ms is None
    assert not SyncPair(_sym(1.0), None).within(200)


def test_match_pairs_nearest_and_reports_unmatched():
    visual = [_sym(1.0), _sym(5.0, "oil")]
    acoustic = [_chime(1.05), _chime(1.3), _chime(9.0)]
    pairs = match_events(visual, acoustic)
    assert [(p.visual and p.visual.onset_s, p.acoustic and p.acoustic.onset_s) for p in pairs] == [
        (1.0, 1.05),
        (None, 1.3),
        (5.0, None),
        (None, 9.0),
    ]


def test_match_respects_search_window():
    pairs = match_events([_sym(1.0)], [_chime(0.2)], window_s=(-0.5, 1.5))
    assert [p.latency_ms for p in pairs] == [None, None]


def test_match_empty_inputs():
    assert match_events([], []) == []
    [pair] = match_events([_sym(1.0)], [])
    assert pair.acoustic is None

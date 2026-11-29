"""Image-sound synchronisation: pair visual and acoustic events and measure latency."""

from collections.abc import Sequence
from dataclasses import dataclass

from hmi_testbench.events import Event


@dataclass(frozen=True)
class SyncPair:
    visual: Event | None
    acoustic: Event | None

    @property
    def latency_ms(self) -> float | None:
        """Acoustic onset minus visual onset (positive = sound lags the image)."""
        if self.visual is None or self.acoustic is None:
            return None
        return (self.acoustic.onset_s - self.visual.onset_s) * 1000

    def within(self, max_latency_ms: float) -> bool:
        latency = self.latency_ms
        return latency is not None and abs(latency) <= max_latency_ms


def match_events(
    visual: Sequence[Event],
    acoustic: Sequence[Event],
    window_s: tuple[float, float] = (-0.5, 1.5),
) -> list[SyncPair]:
    """Greedy one-to-one pairing by smallest |latency| inside the search window.

    Unpaired events are returned with ``None`` on the other side; the result is
    sorted by the earliest onset of each pair.
    """
    candidates = sorted(
        (abs(a.onset_s - v.onset_s), i, j)
        for i, v in enumerate(visual)
        for j, a in enumerate(acoustic)
        if window_s[0] <= a.onset_s - v.onset_s <= window_s[1]
    )
    used_v: set[int] = set()
    used_a: set[int] = set()
    pairs = []
    for _, i, j in candidates:
        if i not in used_v and j not in used_a:
            used_v.add(i)
            used_a.add(j)
            pairs.append(SyncPair(visual[i], acoustic[j]))
    pairs += [SyncPair(v, None) for i, v in enumerate(visual) if i not in used_v]
    pairs += [SyncPair(None, a) for j, a in enumerate(acoustic) if j not in used_a]
    return sorted(pairs, key=lambda p: min(e.onset_s for e in (p.visual, p.acoustic) if e is not None))

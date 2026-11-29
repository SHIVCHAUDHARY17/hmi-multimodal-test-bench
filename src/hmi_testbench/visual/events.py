"""Per-frame detections -> debounced onset/offset events."""

from collections.abc import Sequence

from hmi_testbench.events import Event


def frames_to_events(
    labels: Sequence[str | None],
    scores: Sequence[float],
    fps: float,
    kind: str,
    min_frames: int = 2,
) -> list[Event]:
    """Run-length encode identical non-empty labels; drop runs shorter than ``min_frames``.

    Onset is the start time of the first frame of a run, offset the start
    time of the first frame after it.
    """
    if len(labels) != len(scores):
        raise ValueError("labels and scores must have the same length")
    events: list[Event] = []
    start = 0
    for i in range(1, len(labels) + 1):
        if i < len(labels) and labels[i] == labels[start]:
            continue
        label = labels[start]
        if label and i - start >= min_frames:
            run = scores[start:i]
            events.append(Event(kind, label, start / fps, i / fps, float(sum(run) / len(run))))
        start = i
    return events

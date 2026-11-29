"""Common event type produced by the visual and acoustic analysers."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Event:
    kind: str  # "symbol" | "text" | "chime"
    label: str
    onset_s: float
    offset_s: float
    confidence: float
    details: dict = field(default_factory=dict, compare=False)

    @property
    def duration_s(self) -> float:
        return self.offset_s - self.onset_s

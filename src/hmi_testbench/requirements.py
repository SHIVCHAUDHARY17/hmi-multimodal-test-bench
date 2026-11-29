"""Requirement catalogue (YAML) and requirement-based PASS/FAIL evaluation."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import yaml

from hmi_testbench.events import Event
from hmi_testbench.sync import SyncPair, match_events
from hmi_testbench.visual.ocr import text_contains, text_similarity

CHECKS = ("symbol", "text", "chime", "latency")
_FIELDS = ("id", "title", "trigger", "symbol", "text_contains", "chime", "max_latency_ms")


@dataclass(frozen=True)
class Requirement:
    id: str
    title: str
    trigger: str
    symbol: str
    text_contains: str
    chime: str
    max_latency_ms: float


def load_requirements(path: Path) -> list[Requirement]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    entries = data.get("requirements")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{path}: expected a non-empty 'requirements' list")
    requirements = []
    for entry in entries:
        missing = [f for f in _FIELDS if f not in entry]
        if missing:
            raise ValueError(f"{path}: requirement {entry.get('id', '?')} is missing {', '.join(missing)}")
        req = Requirement(**{f: entry[f] for f in _FIELDS})
        if req.max_latency_ms <= 0:
            raise ValueError(f"{path}: {req.id} max_latency_ms must be positive")
        requirements.append(req)
    ids = [r.id for r in requirements]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate requirement ids")
    return requirements


@dataclass(frozen=True)
class Observation:
    symbol_events: Sequence[Event]
    text_events: Sequence[Event]
    chime_events: Sequence[Event]


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class RequirementResult:
    requirement: Requirement
    checks: tuple[CheckResult, ...]
    latency_ms: float | None

    @property
    def verdict(self) -> str:
        return "PASS" if all(c.passed for c in self.checks) else "FAIL"

    @property
    def failed_checks(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.checks if not c.passed)

    @property
    def reason(self) -> str:
        failed = [f"{c.name}: {c.detail}" for c in self.checks if not c.passed]
        return "; ".join(failed) if failed else "all checks passed"


def _labels(events: Sequence[Event]) -> str:
    return ", ".join(f"'{e.label}'" for e in events) or "none"


def _check_symbol(req: Requirement, symbols: list[Event], obs: Observation) -> CheckResult:
    if symbols:
        e = symbols[0]
        return CheckResult("symbol", True, f"'{e.label}' shown {e.onset_s:.2f}-{e.offset_s:.2f} s (score {e.confidence:.2f})")
    return CheckResult("symbol", False, f"'{req.symbol}' not detected (seen: {_labels(obs.symbol_events)})")


def _check_text(req: Requirement, obs: Observation) -> tuple[CheckResult, list[Event]]:
    texts = [e for e in obs.text_events if text_contains(e.label, req.text_contains)]
    if texts:
        e = texts[0]
        sim = text_similarity(e.label, req.text_contains)
        return CheckResult("text", True, f"'{e.label}' contains '{req.text_contains}' (similarity {sim:.2f})"), texts
    return CheckResult("text", False, f"no message containing '{req.text_contains}' (seen: {_labels(obs.text_events)})"), texts


def _check_chime(req: Requirement, chime: Event | None) -> CheckResult:
    if chime is None:
        return CheckResult("chime", False, f"expected '{req.chime}', no warning chime detected")
    d = chime.details
    features = f"{d.get('freq_hz', 0):.0f} Hz, {d.get('pulses', 0)} pulse(s) of {d.get('pulse_ms', 0):.0f} ms"
    if chime.label == req.chime:
        return CheckResult("chime", True, f"'{chime.label}' at {chime.onset_s:.3f} s ({features})")
    return CheckResult("chime", False, f"expected '{req.chime}', detected '{chime.label}' ({features})")


def _paired_chime(visual: Event, chimes: Sequence[Event]) -> SyncPair:
    return next(p for p in match_events([visual], chimes) if p.visual is visual)


def _check_latency(req: Requirement, symbol: Event | None, chimes: Sequence[Event]) -> tuple[CheckResult, float | None]:
    if symbol is None:
        return CheckResult("latency", False, f"not measurable: no '{req.symbol}' symbol onset"), None
    pair = _paired_chime(symbol, chimes)
    if pair.acoustic is None:
        return CheckResult("latency", False, "not measurable: no chime near the symbol onset"), None
    latency = pair.latency_ms
    if pair.within(req.max_latency_ms):
        return CheckResult("latency", True, f"{latency:.0f} ms (limit ±{req.max_latency_ms:.0f} ms)"), latency
    return CheckResult("latency", False, f"{latency:.0f} ms exceeds ±{req.max_latency_ms:.0f} ms"), latency


def evaluate(req: Requirement, obs: Observation) -> RequirementResult:
    symbols = [e for e in obs.symbol_events if e.label == req.symbol]
    symbol_check = _check_symbol(req, symbols, obs)
    text_check, texts = _check_text(req, obs)

    # The chime belonging to this warning is the one closest to the warning's
    # visual onset (symbol, else message); without any visual cue take the first.
    reference = (symbols or texts or [None])[0]
    if reference is not None:
        chime = _paired_chime(reference, obs.chime_events).acoustic
    else:
        chime = obs.chime_events[0] if obs.chime_events else None

    latency_check, latency = _check_latency(req, symbols[0] if symbols else None, obs.chime_events)
    return RequirementResult(req, (symbol_check, text_check, _check_chime(req, chime), latency_check), latency)


def evaluate_stimulus(requirements: Sequence[Requirement], stimulus: str, obs: Observation) -> list[RequirementResult]:
    """Evaluate every requirement triggered by ``stimulus``."""
    return [evaluate(req, obs) for req in requirements if req.trigger == stimulus]

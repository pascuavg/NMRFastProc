"""Settings for all steps, stored as one JSON file. Defaults suit CPMG plasma at high field.

Baseline parameters are stored under "params". Unknown keys are ignored, so
files from older versions still load.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path

from .baseline import BaselineParams


@dataclass
class TransformSettings:
    window: str = "em"
    lb: float = 0.3
    si: int = 0             # 0 follows the dataset's procs


@dataclass
class PhaseSettings:
    # blood-plasma excludes a wider water region and urea, whose exchange-broadened
    # line biases the first-order phase. consensus uses one P1 for the whole study.
    preset: str = "blood-plasma"
    strategy: str = "consensus"
    gamma: float = 6.0


@dataclass
class ReferenceSettings:
    compound: str = "TSP/DSS"
    ppm: float = 0.0


@dataclass
class PipelineSettings:
    transform: TransformSettings = field(default_factory=TransformSettings)
    phase: PhaseSettings = field(default_factory=PhaseSettings)
    baseline: BaselineParams = field(default_factory=BaselineParams)
    reference: ReferenceSettings = field(default_factory=ReferenceSettings)


def _section(data: dict, name: str, kind):
    raw = data.get(name) if isinstance(data.get(name), dict) else {}
    return kind(**{k: v for k, v in raw.items() if k in {f.name for f in fields(kind)}})


def save(path, s: PipelineSettings, note: str = "") -> Path:
    path = Path(path)
    path.write_text(json.dumps({
        "saved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "note": note,
        "transform": asdict(s.transform), "phase": asdict(s.phase), "params": s.baseline.to_dict(),
        "reference": asdict(s.reference),
    }, indent=2, sort_keys=True), encoding="utf-8")
    return path


def load(path) -> PipelineSettings:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not any(k in data for k in ("params", "transform", "phase")):
        raise ValueError("not a settings file")
    return PipelineSettings(_section(data, "transform", TransformSettings),
                            _section(data, "phase", PhaseSettings),
                            BaselineParams.from_dict(data.get("params") or {}),
                            _section(data, "reference", ReferenceSettings))


def describe(path) -> str:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    if not isinstance(data, dict):
        return ""
    return " · ".join(x for x in (str(data.get("saved_utc", ""))[:10], str(data.get("note", ""))) if x)

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class TrainingRecord:
    position_type: str  # "startpos"
    moves: list[str]
    next_move: str
    meta: dict[str, Any] = field(default_factory=dict)

    def to_json_obj(self) -> dict[str, Any]:
        return asdict(self)

"""USI position parsing and legal-move helpers (cshogi)."""

from __future__ import annotations

import cshogi
from cshogi import Board


def new_board_from_position_args(args: str) -> Board:
    """Build a board from the string after the ``position`` token (USI)."""
    parts = args.split()
    if not parts:
        return Board()
    if parts[0] == "startpos":
        b = Board()
        if "moves" in parts:
            i = parts.index("moves")
            for m in parts[i + 1 :]:
                b.push_usi(m)
        return b
    if parts[0] == "sfen":
        if "moves" in parts:
            mi = parts.index("moves")
            sfen = " ".join(parts[1:mi])
            b = Board(sfen)
            for m in parts[mi + 1 :]:
                b.push_usi(m)
            return b
        sfen = " ".join(parts[1:])
        return Board(sfen)
    raise ValueError(f"Unsupported position args: {args[:80]!r}")


def legal_usi_moves(b: Board) -> list[str]:
    return [cshogi.move_to_usi(m) for m in b.legal_moves]


def pick_first_legal(ordered_candidates: list[str], legal: set[str]) -> str | None:
    for c in ordered_candidates:
        if c in legal:
            return c
    return None

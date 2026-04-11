from __future__ import annotations

import cshogi
from cshogi import Board

from shogi_llm.book.parser import BookBlock, BookLine


def normalize_sfen(sfen: str) -> str:
    b = Board(sfen)
    return b.sfen()


def startpos_sfen() -> str:
    return Board().sfen()


def apply_book_line(sfen: str, line: BookLine) -> str:
    """Apply the side-to-move's move only; return normalized child SFEN.

    Opponent reply in the book line is metadata (expected response / stats), not
    used to link ``sfen`` blocks — those blocks are typically sorted by SFEN.
    """
    b = Board(sfen)
    b.push_usi(line.move)
    return normalize_sfen(b.sfen())


def is_legal_usi(sfen: str, usi_move: str) -> bool:
    b = Board(sfen)
    for m in b.legal_moves:
        if cshogi.move_to_usi(m) == usi_move:
            return True
    return False


def neighbors_from_block(block: BookBlock) -> list[tuple[str, tuple[str, ...]]]:
    """Return list of (child_sfen, path_suffix) for each line in the block.

    path_suffix is USI moves appended to reach child from this node's position.
    """
    out: list[tuple[str, tuple[str, ...]]] = []
    for line in block.lines:
        suffix = (line.move,)
        child = apply_book_line(block.sfen, line)
        out.append((child, suffix))
    return out


def index_blocks_by_sfen(blocks: list[BookBlock]) -> dict[str, BookBlock]:
    d: dict[str, BookBlock] = {}
    for bl in blocks:
        key = normalize_sfen(bl.sfen)
        if key in d:
            # Later block wins; log could be added
            pass
        d[key] = BookBlock(sfen=key, lines=bl.lines)
    return d

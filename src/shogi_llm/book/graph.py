from __future__ import annotations

import cshogi
from cshogi import Board

from shogi_llm.book.parser import BookBlock, BookLine


def normalize_sfen(sfen: str) -> str:
    b = Board(sfen)
    return b.sfen()


def startpos_sfen() -> str:
    return Board().sfen()


def startpos_key() -> int:
    return Board().zobrist_hash()


def position_key(sfen_or_board: str | Board) -> int:
    """局面キー（盤＋持ち駒＋手番）。SFEN の手数部の違いは無視される。"""
    if isinstance(sfen_or_board, Board):
        return sfen_or_board.zobrist_hash()
    return Board(sfen_or_board).zobrist_hash()


def apply_book_line_with_key(sfen: str, line: BookLine) -> tuple[int, str]:
    """1 手だけ適用し、(子局面キー, 正規化した子 SFEN) を返す。"""
    b = Board(sfen)
    b.push_usi(line.move)
    return b.zobrist_hash(), normalize_sfen(b.sfen())


def apply_book_line(sfen: str, line: BookLine) -> str:
    """Apply the side-to-move's move only; return normalized child SFEN.

    Opponent reply in the book line is metadata (expected response / stats), not
    used to link ``sfen`` blocks — those blocks are typically sorted by SFEN.
    """
    _, child = apply_book_line_with_key(sfen, line)
    return child


def is_legal_usi(sfen: str, usi_move: str) -> bool:
    b = Board(sfen)
    for m in b.legal_moves:
        if cshogi.move_to_usi(m) == usi_move:
            return True
    return False


def neighbors_from_block(block: BookBlock) -> list[tuple[int, tuple[str, ...]]]:
    """Return list of (child_position_key, path_suffix) for each line in the block.

    path_suffix is USI moves appended to reach child from this node's position.
    """
    out: list[tuple[int, tuple[str, ...]]] = []
    for line in block.lines:
        suffix = (line.move,)
        child_key, _ = apply_book_line_with_key(block.sfen, line)
        out.append((child_key, suffix))
    return out


def index_blocks_by_position_key(blocks: list[BookBlock]) -> dict[int, BookBlock]:
    """SFEN 文字列ではなく局面キーでブロックを束ねる。同一キーは行をマージする。

    代表 SFEN はそのキーで最初に現れたブロックを ``normalize_sfen`` したもの。
    同一 ``move`` の行が複数あれば ``eval_value`` が大きい方を残す。

    行の並びは **パース順**（ファイルで先に現れたブロック → ブロック内の上から順）。
    やねうら王の定跡では「先頭行が最善候補」とされるため、
    ``only_best_line`` で先頭1手を使う場合はこの順序が意味を持つ。
    """
    groups: dict[int, list[BookBlock]] = {}
    repr_sfen: dict[int, str] = {}

    for bl in blocks:
        k = position_key(bl.sfen)
        if k not in groups:
            groups[k] = []
            repr_sfen[k] = normalize_sfen(bl.sfen)
        groups[k].append(bl)

    out: dict[int, BookBlock] = {}
    for k, bls in groups.items():
        by_move: dict[str, BookLine] = {}
        move_order: list[str] = []
        for bl in bls:
            for line in bl.lines:
                prev = by_move.get(line.move)
                if prev is None:
                    by_move[line.move] = line
                    move_order.append(line.move)
                elif line.eval_value > prev.eval_value:
                    by_move[line.move] = line
        merged_lines = tuple(by_move[m] for m in move_order)
        out[k] = BookBlock(sfen=repr_sfen[k], lines=merged_lines)
    return out

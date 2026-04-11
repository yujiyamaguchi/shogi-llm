from __future__ import annotations

import json
import logging
from collections import deque
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

from shogi_llm.book.graph import (
    apply_book_line,
    index_blocks_by_sfen,
    is_legal_usi,
    startpos_sfen,
)
from shogi_llm.book.parser import BookBlock, parse_yaneura_db
from shogi_llm.data.schema import TrainingRecord

logger = logging.getLogger(__name__)

TranspositionPolicy = Literal["shortest_moves", "all_paths"]


def _path_suffix_for_line(line) -> list[str]:
    """One ply per book line (see graph.apply_book_line)."""
    return [line.move]


def bfs_shortest_paths(blocks: list[BookBlock]) -> dict[str, list[str]]:
    """First-hit BFS paths from startpos (shortest number of plies in the book graph)."""
    by_sfen = index_blocks_by_sfen(blocks)
    root = startpos_sfen()
    path_to: dict[str, list[str]] = {}
    q: deque[tuple[str, list[str]]] = deque()
    q.append((root, []))

    while q:
        cur, path = q.popleft()
        if cur in path_to:
            continue
        path_to[cur] = path
        block = by_sfen.get(cur)
        if block is None:
            continue
        for line in block.lines:
            child_sfen = apply_book_line(cur, line)
            suffix = _path_suffix_for_line(line)
            q.append((child_sfen, path + suffix))

    return path_to


def enumerate_all_paths(blocks: list[BookBlock]) -> dict[str, list[list[str]]]:
    """All distinct move sequences reaching each SFEN (can be exponential — use carefully)."""
    by_sfen = index_blocks_by_sfen(blocks)
    root = startpos_sfen()
    result: dict[str, list[list[str]]] = {}
    q: deque[tuple[str, list[str]]] = deque()
    q.append((root, []))

    while q:
        cur, path = q.popleft()
        block = by_sfen.get(cur)
        if block is None:
            continue
        for line in block.lines:
            child_sfen = apply_book_line(cur, line)
            new_path = path + _path_suffix_for_line(line)
            if child_sfen not in result:
                result[child_sfen] = []
            if new_path not in result[child_sfen]:
                result[child_sfen].append(new_path)
            q.append((child_sfen, new_path))

    return result


def book_to_records(
    blocks: list[BookBlock],
    *,
    book_file: str,
    only_best_line: bool = True,
    policy: TranspositionPolicy = "shortest_moves",
) -> list[TrainingRecord]:
    by_sfen = index_blocks_by_sfen(blocks)
    path_shortest = bfs_shortest_paths(blocks)

    if policy == "shortest_moves":
        path_items: list[tuple[str, list[str]]] = [
            (sf, path_shortest[sf]) for sf in by_sfen if sf in path_shortest
        ]
    else:
        all_p = enumerate_all_paths(blocks)
        path_items = []
        for sf, paths in all_p.items():
            if sf not in by_sfen:
                continue
            for p in paths:
                path_items.append((sf, p))

    unreachable = [sf for sf in by_sfen if sf not in path_shortest]
    for u in unreachable:
        logger.warning("Unreachable SFEN (skipped): %s", u[:80])

    records: list[TrainingRecord] = []

    for sf, moves in path_items:
        block = by_sfen[sf]
        if not block.lines:
            continue
        lines = list(block.lines[:1] if only_best_line else block.lines)
        for rank, line in enumerate(lines):
            next_m = line.move
            if not is_legal_usi(sf, next_m):
                logger.error("Illegal next_move %s at SFEN %s — skipping line", next_m, sf[:60])
                continue
            records.append(
                TrainingRecord(
                    position_type="startpos",
                    moves=list(moves),
                    next_move=next_m,
                    meta={
                        "source": "yaneura_book",
                        "book_file": book_file,
                        "sfen": sf,
                        "eval": line.eval_value,
                        "depth": line.depth,
                        "count": line.count,
                        "line_rank": rank,
                    },
                )
            )

    return records


def iter_jsonl_lines(records: list[TrainingRecord]) -> Iterator[str]:
    for r in records:
        yield json.dumps(r.to_json_obj(), ensure_ascii=False)


def write_jsonl(path: Path | str, records: list[TrainingRecord]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for line in iter_jsonl_lines(records):
            f.write(line + "\n")


def load_book_and_convert(
    book_path: Path | str,
    *,
    only_best_line: bool = True,
    policy: TranspositionPolicy = "shortest_moves",
) -> list[TrainingRecord]:
    _, blocks = parse_yaneura_db(book_path)
    return book_to_records(
        blocks,
        book_file=str(Path(book_path).name),
        only_best_line=only_best_line,
        policy=policy,
    )

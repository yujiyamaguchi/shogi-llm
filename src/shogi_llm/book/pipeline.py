from __future__ import annotations

import json
import logging
import time
from collections import deque
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

from shogi_llm.book.graph import (
    apply_book_line_with_key,
    index_blocks_by_position_key,
    is_legal_usi,
    startpos_key,
    startpos_sfen,
)
from shogi_llm.book.parser import BookBlock, parse_yaneura_db
from shogi_llm.data.schema import TrainingRecord

logger = logging.getLogger(__name__)

# 大規模定跡では BFS が数百万局面になることがある。進捗を出す間隔。
_BFS_LOG_INTERVAL = 50_000
_BFS_LOG_SECONDS = 30.0

TranspositionPolicy = Literal["shortest_moves", "all_paths"]


def _path_suffix_for_line(line) -> list[str]:
    """One ply per book line (see graph.apply_book_line)."""
    return [line.move]


def bfs_shortest_paths(
    blocks: list[BookBlock],
    *,
    by_key: dict[int, BookBlock] | None = None,
) -> tuple[dict[int, list[str]], dict[int, str]]:
    """First-hit BFS paths from startpos (shortest number of plies in the book graph)."""
    if by_key is None:
        by_key = index_blocks_by_position_key(blocks)

    key_to_sfen: dict[int, str] = {k: bl.sfen for k, bl in by_key.items()}
    root_k = startpos_key()
    if root_k not in key_to_sfen:
        key_to_sfen[root_k] = startpos_sfen()

    path_to: dict[int, list[str]] = {}
    q: deque[tuple[int, list[str]]] = deque()
    q.append((root_k, []))
    pops = 0
    t0 = time.perf_counter()
    last_wall = t0

    while q:
        cur, path = q.popleft()
        pops += 1
        now = time.perf_counter()
        if now - last_wall >= _BFS_LOG_SECONDS:
            logger.info(
                "BFS 進捗（経過 %.0fs）: 展開 %d 局面、キュー残り %d",
                now - t0,
                pops,
                len(q),
            )
            last_wall = now
        if pops % _BFS_LOG_INTERVAL == 0:
            elapsed = now - t0
            logger.info(
                "BFS 進捗: 展開 %d 局面、キュー残り %d、経過 %.1fs",
                pops,
                len(q),
                elapsed,
            )
        if cur in path_to:
            continue
        path_to[cur] = path
        block = by_key.get(cur)
        if block is None:
            continue
        sfen = key_to_sfen[cur]
        for line in block.lines:
            child_key, child_sfen = apply_book_line_with_key(sfen, line)
            if child_key not in key_to_sfen:
                key_to_sfen[child_key] = child_sfen
            suffix = _path_suffix_for_line(line)
            q.append((child_key, path + suffix))

    logger.info(
        "BFS 完了: 到達局面 %d、キュー処理 %d、所要 %.1fs",
        len(path_to),
        pops,
        time.perf_counter() - t0,
    )
    return path_to, key_to_sfen


def enumerate_all_paths(
    blocks: list[BookBlock],
    *,
    by_key: dict[int, BookBlock] | None = None,
) -> dict[int, list[list[str]]]:
    """All distinct move sequences reaching each position (can be exponential — use carefully)."""
    if by_key is None:
        by_key = index_blocks_by_position_key(blocks)

    key_to_sfen: dict[int, str] = {k: bl.sfen for k, bl in by_key.items()}
    root_k = startpos_key()
    if root_k not in key_to_sfen:
        key_to_sfen[root_k] = startpos_sfen()

    result: dict[int, list[list[str]]] = {}
    q: deque[tuple[int, list[str]]] = deque()
    q.append((root_k, []))

    while q:
        cur, path = q.popleft()
        block = by_key.get(cur)
        if block is None:
            continue
        sfen = key_to_sfen[cur]
        for line in block.lines:
            child_key, child_sfen = apply_book_line_with_key(sfen, line)
            if child_key not in key_to_sfen:
                key_to_sfen[child_key] = child_sfen
            new_path = path + _path_suffix_for_line(line)
            if child_key not in result:
                result[child_key] = []
            if new_path not in result[child_key]:
                result[child_key].append(new_path)
            q.append((child_key, new_path))

    return result


def book_to_records(
    blocks: list[BookBlock],
    *,
    book_file: str,
    only_best_line: bool = True,
    policy: TranspositionPolicy = "shortest_moves",
) -> list[TrainingRecord]:
    by_key = index_blocks_by_position_key(blocks)
    path_shortest, key_to_sfen = bfs_shortest_paths(blocks, by_key=by_key)

    if policy == "shortest_moves":
        path_items: list[tuple[int, list[str]]] = [
            (pk, path_shortest[pk]) for pk in by_key if pk in path_shortest
        ]
    else:
        all_p = enumerate_all_paths(blocks, by_key=by_key)
        path_items = []
        for pk, paths in all_p.items():
            if pk not in by_key:
                continue
            for p in paths:
                path_items.append((pk, p))

    unreachable = [pk for pk in by_key if pk not in path_shortest]
    for u in unreachable:
        logger.warning(
            "Unreachable position (skipped): key=%s sfen=%s",
            u,
            by_key[u].sfen[:80],
        )

    records: list[TrainingRecord] = []
    n_items = len(path_items)
    logger.info("学習レコード生成: %d 局面を処理します", n_items)
    t_build = time.perf_counter()
    done = 0

    for pos_k, moves in path_items:
        block = by_key[pos_k]
        if not block.lines:
            continue
        sfen = key_to_sfen.get(pos_k, block.sfen)
        lines = list(block.lines[:1] if only_best_line else block.lines)
        for rank, line in enumerate(lines):
            next_m = line.move
            if not is_legal_usi(sfen, next_m):
                logger.error(
                    "Illegal next_move %s at key %s — skipping line",
                    next_m,
                    pos_k,
                )
                continue
            records.append(
                TrainingRecord(
                    position_type="startpos",
                    moves=list(moves),
                    next_move=next_m,
                    meta={
                        "source": "yaneura_book",
                        "book_file": book_file,
                        "sfen": sfen,
                        "position_key": str(pos_k),
                        "eval": line.eval_value,
                        "depth": line.depth,
                        "count": line.count,
                        "line_rank": rank,
                    },
                )
            )
        done += 1
        if done % _BFS_LOG_INTERVAL == 0:
            logger.info(
                "レコード生成: %d / %d 局面（%.1fs）",
                done,
                n_items,
                time.perf_counter() - t_build,
            )

    logger.info(
        "レコード生成完了: %d 件、所要 %.1fs",
        len(records),
        time.perf_counter() - t_build,
    )
    return records


def iter_jsonl_lines(records: list[TrainingRecord]) -> Iterator[str]:
    for r in records:
        yield json.dumps(r.to_json_obj(), ensure_ascii=False)


def write_jsonl(path: Path | str, records: list[TrainingRecord]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    t0 = time.perf_counter()
    with p.open("w", encoding="utf-8") as f:
        for line in iter_jsonl_lines(records):
            f.write(line + "\n")
            n += 1
            if n % 200_000 == 0:
                logger.info(
                    "JSONL 書き込み: %d 行、経過 %.1fs",
                    n,
                    time.perf_counter() - t0,
                )
    if n:
        logger.info("JSONL 書き込み完了: %d 行、所要 %.1fs", n, time.perf_counter() - t0)


def load_book_and_convert(
    book_path: Path | str,
    *,
    only_best_line: bool = True,
    policy: TranspositionPolicy = "shortest_moves",
    parse_log_every_blocks: int | None = None,
) -> list[TrainingRecord]:
    t_parse = time.perf_counter()
    _, blocks = parse_yaneura_db(book_path, log_every_blocks=parse_log_every_blocks)
    logger.info(
        "パース段階終了（%.1fs）→ BFS・レコード生成へ",
        time.perf_counter() - t_parse,
    )
    return book_to_records(
        blocks,
        book_file=str(Path(book_path).name),
        only_best_line=only_best_line,
        policy=policy,
    )

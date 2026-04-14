import json
from pathlib import Path

from cshogi import Board

from shogi_llm.book.graph import (
    apply_book_line_with_key,
    index_blocks_by_position_key,
    position_key,
)
from shogi_llm.book.parser import BookBlock, BookLine
from shogi_llm.book.pipeline import bfs_shortest_paths, load_book_and_convert

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "wiki_sample.db"


def test_merge_preserves_file_order_of_moves():
    """やねうら王の「先頭行が本命」に合わせ、同一ブロック内の行順を維持する。"""
    s = Board().sfen()
    first = BookLine(
        move="2g2f",
        opponent_reply="none",
        eval_value=1,
        depth=0,
        count=0,
    )
    second = BookLine(
        move="1g1f",
        opponent_reply="none",
        eval_value=2,
        depth=0,
        count=0,
    )
    bl = BookBlock(sfen=s, lines=(first, second))
    merged = index_blocks_by_position_key([bl])
    k = position_key(s)
    lines = merged[k].lines
    assert [ln.move for ln in lines] == ["2g2f", "1g1f"]


def test_merge_b0_b1_blocks_single_tree():
    """同一盤面が SFEN 手数部だけ異なるとき、マージ後 BFS で 1 本の最短経路木になる。"""
    s_b0 = Board().sfen().replace("b - 1", "b - 0")
    s_b1 = Board().sfen()
    assert position_key(s_b0) == position_key(s_b1)
    line_hi = BookLine(
        move="7g7f",
        opponent_reply="none",
        eval_value=10,
        depth=0,
        count=1,
    )
    line_lo = BookLine(
        move="7g7f",
        opponent_reply="none",
        eval_value=5,
        depth=0,
        count=1,
    )
    bl0 = BookBlock(sfen=s_b0, lines=(line_lo,))
    bl1 = BookBlock(sfen=s_b1, lines=(line_hi,))
    merged = index_blocks_by_position_key([bl0, bl1])
    assert len(merged) == 1
    only = next(iter(merged.values()))
    assert only.lines[0].eval_value == 10

    path_to, _ = bfs_shortest_paths([bl0, bl1])
    root_k = position_key(s_b1)
    assert root_k in path_to
    assert path_to[root_k] == []
    child_k, _ = apply_book_line_with_key(s_b1, line_hi)
    assert child_k in path_to
    assert path_to[child_k] == ["7g7f"]


def test_jsonl_shortest_best_line():
    recs = load_book_and_convert(FIXTURE, only_best_line=True, policy="shortest_moves")
    assert len(recs) >= 2
    root = [r for r in recs if r.moves == []]
    assert root and root[0].next_move == "7g7f"
    line = json.dumps(root[0].to_json_obj())
    assert "startpos" in line and "7g7f" in line

import json
from pathlib import Path

from shogi_llm.book.pipeline import load_book_and_convert

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "wiki_sample.db"


def test_jsonl_shortest_best_line():
    recs = load_book_and_convert(FIXTURE, only_best_line=True, policy="shortest_moves")
    assert len(recs) >= 2
    root = [r for r in recs if r.moves == []]
    assert root and root[0].next_move == "7g7f"
    line = json.dumps(root[0].to_json_obj())
    assert "startpos" in line and "7g7f" in line

from pathlib import Path

from shogi_llm.book.parser import parse_yaneura_db

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "wiki_sample.db"


def test_parse_wiki_sample():
    header, blocks = parse_yaneura_db(FIXTURE)
    assert header is not None
    assert "YANEURAOU" in header
    assert len(blocks) == 2
    assert blocks[0].lines[0].move == "7g7f"
    assert blocks[0].lines[0].opponent_reply == "3c3d"
    assert blocks[1].lines[0].move == "3c3d"

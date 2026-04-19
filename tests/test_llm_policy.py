"""USI 局面から学習と同じユーザプロンプトへ変換するヘルパのテスト。"""

from cshogi import Board

from shogi_llm.training.dataset import moves_to_user_prompt, record_to_conversation
from shogi_llm.usi.engine import parse_usi_moves_from_text
from shogi_llm.usi.llm_policy import board_to_moves_usi


def test_moves_to_user_prompt_matches_record() -> None:
    row = {"moves": ["7g7f"], "next_move": "3c3d"}
    conv = record_to_conversation(row)
    assert conv[0]["content"] == moves_to_user_prompt(["7g7f"])


def test_board_to_moves_usi() -> None:
    b = Board()
    b.push_usi("7g7f")
    assert board_to_moves_usi(b) == ["7g7f"]


def test_parse_usi_moves_from_text_extracts_normal_and_drop_moves() -> None:
    text = "候補は 7g7f, P*5e, 2b3c+ です"
    assert parse_usi_moves_from_text(text) == ["7g7f", "P*5e", "2b3c+"]

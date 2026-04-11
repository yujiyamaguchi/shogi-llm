from shogi_llm.training.dataset import record_to_conversation


def test_record_to_conversation():
    row = {"moves": ["7g7f"], "next_move": "3c3d"}
    c = record_to_conversation(row)
    assert c[0]["role"] == "user"
    assert "position startpos moves 7g7f" in c[0]["content"]
    assert c[1]["content"] == "3c3d"

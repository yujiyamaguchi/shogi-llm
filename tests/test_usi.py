from io import StringIO

from shogi_llm.usi.engine import run_usi_loop
from shogi_llm.usi.state import new_board_from_position_args


def test_startpos_moves():
    b = new_board_from_position_args("startpos moves 7g7f")
    assert b.move_number == 2


def test_usi_session_mock():
    inp = StringIO(
        "usi\nisready\nposition startpos\ngo btime 0 wtime 0 byoyomi 0\nquit\n"
    )
    out = StringIO()
    run_usi_loop(stdin=inp, stdout=out)
    s = out.getvalue()
    assert "usiok" in s
    assert "readyok" in s
    assert "bestmove" in s

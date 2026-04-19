from io import StringIO

from shogi_llm.usi.engine import PolicyResult, run_usi_loop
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


def test_usi_session_uses_policy_move_for_position() -> None:
    def policy(_board, legal):
        assert "3c3d" in legal
        return "3c3d"

    inp = StringIO(
        "usi\nisready\nposition startpos moves 7g7f\ngo btime 0 wtime 0 byoyomi 0\nquit\n"
    )
    out = StringIO()
    run_usi_loop(stdin=inp, stdout=out, policy=policy)
    assert "bestmove 3c3d" in out.getvalue()


def test_usi_session_falls_back_when_policy_returns_illegal_move() -> None:
    inp = StringIO(
        "position startpos\ngo btime 0 wtime 0 byoyomi 0\nquit\n"
    )
    out = StringIO()
    run_usi_loop(stdin=inp, stdout=out, policy=lambda _board, _legal: "9z9z")
    s = out.getvalue()
    assert "info string policy returned illegal move" in s
    assert "bestmove" in s


def test_usi_session_emits_policy_info_before_bestmove() -> None:
    def policy(_board, legal):
        return PolicyResult(
            sorted(legal)[0],
            ("hf_debug line1", "hf_debug line2"),
        )

    inp = StringIO("position startpos\ngo\nquit\n")
    out = StringIO()
    run_usi_loop(stdin=inp, stdout=out, policy=policy)
    s = out.getvalue()
    assert "info string hf_debug line1" in s
    assert "info string hf_debug line2" in s
    idx_info = s.index("info string hf_debug line1")
    idx_best = s.index("bestmove")
    assert idx_info < idx_best

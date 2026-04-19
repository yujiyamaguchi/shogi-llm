"""USI 入出力ループ: stdin/stdout、cshogi による合法手、差し替え可能な指し手方針。"""

from __future__ import annotations

import re
import sys
from collections.abc import Callable
from typing import NamedTuple, TextIO

from cshogi import Board

from shogi_llm.usi.state import legal_usi_moves, new_board_from_position_args

USI_INFO_MAX_PAYLOAD = 240


class PolicyResult(NamedTuple):
    """指し手と、ShogiGUI 向け ``info string`` 行（内容のみ・接頭辞なし）。"""

    move: str
    info_lines: tuple[str, ...] = ()


Policy = Callable[[Board, list[str]], str | PolicyResult]
USI_MOVE_RE = re.compile(r"(?:[1-9][a-i][1-9][a-i]\+?|[PLNSGBR]\*[1-9][a-i])")


def _emit_info_payloads(out: Callable[[str], None], payloads: tuple[str, ...]) -> None:
    """1 ペイロードを USI の ``info string`` に分割して出力（長い行対策）。"""
    for payload in payloads:
        line = payload.replace("\r", " ").replace("\n", " ").strip()
        if not line:
            continue
        i = 0
        while i < len(line):
            chunk = line[i : i + USI_INFO_MAX_PAYLOAD]
            out(f"info string {chunk}")
            i += USI_INFO_MAX_PAYLOAD


def _normalize_policy_return(
    raw: str | PolicyResult,
) -> tuple[str, tuple[str, ...]]:
    if isinstance(raw, PolicyResult):
        return raw.move, raw.info_lines
    return raw, ()


def mock_policy_first_legal(_board: Board, legal: list[str]) -> str:
    """モック: USI 辞書順で最初の合法手（決定的）。"""
    return sorted(legal)[0]


def run_usi_loop(
    *,
    name: str = "ShogiLLM-Mock",
    author: str = "shogi-llm",
    policy: Policy | None = None,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
) -> None:
    """USI コマンドを ``quit`` まで読み取る。"""
    policy = policy or mock_policy_first_legal
    sin = stdin or sys.stdin
    sout = stdout or sys.stdout
    board = Board()
    pos_ready = False

    def out(s: str) -> None:
        sout.write(s + "\n")
        sout.flush()

    while True:
        line = sin.readline()
        if not line:
            break
        line = line.strip()
        if not line:
            continue
        if line == "usi":
            out(f"id name {name}")
            out(f"id author {author}")
            out("usiok")
        elif line == "isready":
            out("readyok")
        elif line.startswith("position "):
            args = line[len("position ") :]
            try:
                board = new_board_from_position_args(args)
                pos_ready = True
            except Exception as e:
                out(f"info string Illegal position: {e!s}")
                pos_ready = False
        elif line.startswith("go"):
            if not pos_ready:
                out("bestmove resign")
                continue
            legal = legal_usi_moves(board)
            if not legal:
                out("bestmove resign")
                continue
            raw = policy(board, legal)
            mv, info_payloads = _normalize_policy_return(raw)
            _emit_info_payloads(out, info_payloads)
            if mv not in legal:
                out("info string policy returned illegal move; using first legal")
                mv = sorted(legal)[0]
            out(f"bestmove {mv}")
        elif line == "quit":
            break
        elif line.startswith("stop"):
            pass
        elif line.startswith("setoption"):
            pass


def parse_usi_moves_from_text(text: str) -> list[str]:
    """モデル出力から USI 指し手らしきトークンを抽出（ベストエフォート）。"""
    return USI_MOVE_RE.findall(text)

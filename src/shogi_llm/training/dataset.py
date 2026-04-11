"""JSONL の1行をチャット形式のメッセージ列へ変換する。"""

from __future__ import annotations

from typing import Any


def moves_to_user_prompt(moves: list[str]) -> str:
    """学習・推論で共通のユーザメッセージ（USI の局面説明）。"""
    if moves:
        pos = "position startpos moves " + " ".join(moves)
    else:
        pos = "position startpos"
    return (
        "将棋の定跡に基づき、次の最善手を1手だけUSI形式で答えてください。\n"
        f"{pos}"
    )


def record_to_conversation(row: dict[str, Any]) -> list[dict[str, str]]:
    """JSONL 1 レコードを user/assistant の会話に変換する。"""
    moves = row.get("moves") or []
    nxt = row["next_move"]
    user = moves_to_user_prompt(moves)
    return [
        {"role": "user", "content": user},
        {"role": "assistant", "content": nxt},
    ]

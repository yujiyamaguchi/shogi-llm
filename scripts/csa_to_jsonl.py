#!/usr/bin/env python3
"""floodgate の CSA 棋譜を TrainingRecord JSONL に変換する。"""

from __future__ import annotations

import argparse
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path

import cshogi
from cshogi import Board

from shogi_llm.data.schema import TrainingRecord

logger = logging.getLogger(__name__)

DRAW_RESULTS = {"%SENNICHITE", "%JISHOGI", "%HIKIWAKE", "%CHUDAN"}
MOVE_RE = re.compile(r"^[+-](\d{4}[A-Z]{2})$")
RATE_RE = re.compile(r"^'(?P<side>black|white)_rate:(?P<name>.+):(?P<rate>[0-9]+(?:\.[0-9]+)?)$")
SUMMARY_WIN_RE = re.compile(r"^'summary:[^:]*:(?P<name>.+?)\s+win")


@dataclass
class CsaGame:
    game_id: str
    start_time: str | None
    black_name: str | None
    white_name: str | None
    black_rate: float | None
    white_rate: float | None
    result_tag: str | None
    winner_name: str | None
    loser_side: str | None
    is_draw: bool
    moves_usi: list[str]


def parse_csa_game(path: Path) -> CsaGame | None:
    black_name: str | None = None
    white_name: str | None = None
    black_rate: float | None = None
    white_rate: float | None = None
    game_id = path.stem
    start_time: str | None = None
    result_tag: str | None = None
    winner_name: str | None = None

    b = Board()
    expected_side = "+"
    moves_usi: list[str] = []

    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("N+"):
            black_name = line[2:]
            continue
        if line.startswith("N-"):
            white_name = line[2:]
            continue
        if line.startswith("$EVENT:"):
            game_id = line.removeprefix("$EVENT:")
            continue
        if line.startswith("$START_TIME:"):
            start_time = line.removeprefix("$START_TIME:")
            continue

        m_rate = RATE_RE.match(line)
        if m_rate:
            side = m_rate.group("side")
            rate = float(m_rate.group("rate"))
            if side == "black":
                black_rate = rate
            else:
                white_rate = rate
            continue

        m_summary = SUMMARY_WIN_RE.match(line)
        if m_summary:
            winner_name = m_summary.group("name")
            continue

        m_move = MOVE_RE.match(line)
        if m_move:
            signed = line[0]
            if signed != expected_side:
                logger.debug("手番不一致: %s (%s)", path.name, line)
                return None
            try:
                mv = b.push_csa(m_move.group(1))
            except Exception:
                return None
            usi = cshogi.move_to_usi(mv)
            if usi is None:
                return None
            moves_usi.append(usi)
            expected_side = "-" if expected_side == "+" else "+"
            continue

        if line.startswith("%"):
            result_tag = line
            break

    if not moves_usi:
        return None

    is_draw = bool(result_tag in DRAW_RESULTS or (result_tag and "DRAW" in result_tag))
    loser_side: str | None = None

    if not is_draw:
        if winner_name and black_name and winner_name == black_name:
            loser_side = "-"
        elif winner_name and white_name and winner_name == white_name:
            loser_side = "+"
        else:
            # CSA では結果行 (%TORYO 等) 到達時の手番側が敗者になるのが通常。
            loser_side = expected_side

    return CsaGame(
        game_id=game_id,
        start_time=start_time,
        black_name=black_name,
        white_name=white_name,
        black_rate=black_rate,
        white_rate=white_rate,
        result_tag=result_tag,
        winner_name=winner_name,
        loser_side=loser_side,
        is_draw=is_draw,
        moves_usi=moves_usi,
    )


def passes_filter(game: CsaGame, min_rating: float) -> bool:
    br = game.black_rate
    wr = game.white_rate
    if br is None or wr is None:
        return False

    if game.is_draw:
        return br >= min_rating and wr >= min_rating

    if game.loser_side == "+":
        return br >= min_rating
    if game.loser_side == "-":
        return wr >= min_rating
    return False


def game_to_records(game: CsaGame) -> list[TrainingRecord]:
    records: list[TrainingRecord] = []
    for ply, next_move in enumerate(game.moves_usi):
        moves = game.moves_usi[:ply]
        rec = TrainingRecord(
            position_type="startpos",
            moves=moves,
            next_move=next_move,
            meta={
                "source": "floodgate_csa",
                "game_id": game.game_id,
                "start_time": game.start_time,
                "black_name": game.black_name,
                "white_name": game.white_name,
                "black_rate": game.black_rate,
                "white_rate": game.white_rate,
                "result": game.result_tag,
                "winner_name": game.winner_name,
                "ply": ply + 1,
                "total_plies": len(game.moves_usi),
            },
        )
        records.append(rec)
    return records


def write_jsonl(path: Path, records: list[TrainingRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r.to_json_obj(), ensure_ascii=False) + "\n")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "input_dir",
        type=Path,
        help="CSA ファイルディレクトリ（再帰で *.csa を探索）",
    )
    ap.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("data/processed/floodgate_2018-07_2018-12_r3800.jsonl"),
        help="出力 JSONL",
    )
    ap.add_argument(
        "--min-rating",
        type=float,
        default=3800,
        help="レーティング閾値（既定: 3800）",
    )
    args = ap.parse_args()

    files = sorted(args.input_dir.rglob("*.csa"))
    logger.info("CSA 変換開始: %d ファイル", len(files))

    n_total = 0
    n_parsed = 0
    n_filtered = 0
    n_bad = 0
    records: list[TrainingRecord] = []

    for fp in files:
        n_total += 1
        game = parse_csa_game(fp)
        if game is None:
            n_bad += 1
            continue
        n_parsed += 1
        if not passes_filter(game, args.min_rating):
            n_filtered += 1
            continue
        records.extend(game_to_records(game))

    write_jsonl(args.output, records)

    logger.info(
        "変換完了: 入力=%d 解析成功=%d フィルタ除外=%d 不正=%d 出力レコード=%d -> %s",
        n_total,
        n_parsed,
        n_filtered,
        n_bad,
        len(records),
        args.output,
    )
    print(f"{len(records)} 件を {args.output.resolve()} に書き出しました")


if __name__ == "__main__":
    main()

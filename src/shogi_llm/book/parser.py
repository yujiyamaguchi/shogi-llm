"""やねうら王形式の定跡テキスト（.db）をパースする。"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

HEADER_RE = re.compile(r"^#\s*YANEURAOU-DB\d{4}\s+[\d.]+\s*$")

# 大規模 .db の行パース中に進捗を出す間隔（ブロック数）
_PARSE_BLOCK_LOG_INTERVAL = 50_000


@dataclass(frozen=True, slots=True)
class BookLine:
    move: str
    opponent_reply: str | None  # None when "none"
    eval_value: int
    depth: int
    count: int


@dataclass(frozen=True, slots=True)
class BookBlock:
    sfen: str
    lines: tuple[BookLine, ...]


def _strip_bom(text: str) -> str:
    if text.startswith("\ufeff"):
        return text[1:]
    return text


class _LineReader:
    """全文をメモリに載せず 1 行ずつ読む（大規模 .db で OOM を避ける）。"""

    def __init__(self, path: Path) -> None:
        self._f = path.open(encoding="utf-8", errors="replace")
        self._pushback: str | None = None
        self._first = True
        self.lines_read = 0

    def close(self) -> None:
        self._f.close()

    def readline(self) -> str | None:
        if self._pushback is not None:
            ln = self._pushback
            self._pushback = None
            return ln
        raw = self._f.readline()
        if raw == "":
            return None
        self.lines_read += 1
        s = raw.rstrip("\n")
        if self._first:
            s = _strip_bom(s)
            self._first = False
        return s

    def unread(self, line: str) -> None:
        assert self._pushback is None
        self._pushback = line


def parse_yaneura_db(
    path: Path | str,
    *,
    log_every_blocks: int | None = None,
) -> tuple[str | None, list[BookBlock]]:
    """Parse a YaneuraOu text opening book (.db).

    Returns (header_line_or_none, blocks). Unknown header lines are skipped with lenient parsing.

    大規模ファイルでは ``read_text`` による一括読み込みを行わず、行ストリームでパースする。

    ``log_every_blocks`` を指定すると、そのブロック数ごとに INFO で進捗を出す
    （未指定時は既定間隔）。
    """
    p = Path(path)
    size_mb = p.stat().st_size / (1024 * 1024)
    logger.info(
        "定跡を 1 行ずつ読み込み・パースします（ファイル約 %.1f MiB）。"
        " 全文をメモリに載せません。",
        size_mb,
    )
    interval = log_every_blocks if log_every_blocks is not None else _PARSE_BLOCK_LOG_INTERVAL
    reader = _LineReader(p)
    try:
        return _parse_yaneura_db_lines(reader, log_every_blocks=interval)
    finally:
        reader.close()


def _parse_yaneura_db_lines(
    reader: _LineReader,
    *,
    log_every_blocks: int,
) -> tuple[str | None, list[BookBlock]]:
    header: str | None = None
    blocks: list[BookBlock] = []
    logger.info("SFEN ブロックのパース開始")

    while True:
        line = reader.readline()
        if line is None:
            break
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            if HEADER_RE.match(line) or "YANEURAOU-DB" in line:
                header = line
            continue
        parts = line.split()
        if len(parts) < 2 or parts[0].lower() != "sfen":
            continue
        sfen = " ".join(parts[1:])
        book_lines: list[BookLine] = []

        while True:
            line = reader.readline()
            if line is None:
                break
            inner = line.strip()
            if not inner:
                continue
            if inner.startswith("#"):
                # 元実装と同様、# 行はまだ「外側のループ」で処理する
                reader.unread(line)
                break
            ip = inner.split()
            if len(ip) >= 1 and ip[0].lower() == "sfen":
                reader.unread(line)
                break
            if len(ip) < 5:
                continue
            move, opp, ev_s, dep_s, cnt_s = ip[0], ip[1], ip[2], ip[3], ip[4]
            opp_l = opp.lower()
            opponent_reply = None if opp_l == "none" else opp
            try:
                ev = int(ev_s)
                dep = int(dep_s)
                cnt = int(cnt_s)
            except ValueError:
                continue
            book_lines.append(
                BookLine(
                    move=move,
                    opponent_reply=opponent_reply,
                    eval_value=ev,
                    depth=dep,
                    count=cnt,
                )
            )

        blocks.append(BookBlock(sfen=sfen, lines=tuple(book_lines)))
        nblk = len(blocks)
        if log_every_blocks > 0 and nblk % log_every_blocks == 0:
            logger.info(
                "ブロックパース進捗: %d ブロック（読み込み行数 %d）",
                nblk,
                reader.lines_read,
            )

    logger.info(
        "パース完了: ブロック数 %d、読み込み行数 %d",
        len(blocks),
        reader.lines_read,
    )
    return header, blocks

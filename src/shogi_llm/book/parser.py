"""やねうら王形式の定跡テキスト（.db）をパースする。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

HEADER_RE = re.compile(r"^#\s*YANEURAOU-DB\d{4}\s+[\d.]+\s*$")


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


def parse_yaneura_db(path: Path | str) -> tuple[str | None, list[BookBlock]]:
    """Parse a YaneuraOu text opening book (.db).

    Returns (header_line_or_none, blocks). Unknown header lines are skipped with lenient parsing.
    """
    raw = Path(path).read_text(encoding="utf-8", errors="replace")
    raw = _strip_bom(raw)
    lines = [ln.rstrip("\n") for ln in raw.splitlines()]

    header: str | None = None
    blocks: list[BookBlock] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith("#"):
            if HEADER_RE.match(line) or "YANEURAOU-DB" in line:
                header = line
            i += 1
            continue
        parts = line.split()
        if len(parts) < 2 or parts[0].lower() != "sfen":
            i += 1
            continue
        sfen = " ".join(parts[1:])
        i += 1
        book_lines: list[BookLine] = []
        while i < len(lines):
            inner = lines[i].strip()
            if not inner:
                i += 1
                continue
            if inner.startswith("#"):
                break
            ip = inner.split()
            if len(ip) >= 1 and ip[0].lower() == "sfen":
                break
            if len(ip) < 5:
                i += 1
                continue
            move, opp, ev_s, dep_s, cnt_s = ip[0], ip[1], ip[2], ip[3], ip[4]
            opp_l = opp.lower()
            opponent_reply = None if opp_l == "none" else opp
            try:
                ev = int(ev_s)
                dep = int(dep_s)
                cnt = int(cnt_s)
            except ValueError:
                i += 1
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
            i += 1
        blocks.append(BookBlock(sfen=sfen, lines=tuple(book_lines)))

    return header, blocks

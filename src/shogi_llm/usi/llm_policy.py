"""Hugging Face + LoRA による指し手方針（GPU 推奨）。train_sft で保存した出力ディレクトリを渡す。"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from shogi_llm.training.dataset import moves_to_user_prompt
from shogi_llm.usi.engine import Policy, PolicyResult, parse_usi_moves_from_text
from shogi_llm.usi.state import pick_first_legal

if TYPE_CHECKING:
    from cshogi import Board

logger = logging.getLogger(__name__)


def board_to_moves_usi(board: Board) -> list[str]:
    """局面に至るまでの指し手列（USI）。"""
    import cshogi

    return [cshogi.move_to_usi(m) for m in board.history]


def make_hf_policy(
    base_model: str,
    adapter_root: str | None = None,
    *,
    chat_template: str = "gemma-4",
    max_new_tokens: int = 64,
    hf_debug: bool = True,
    hf_raw_max_chars: int = 800,
    hf_log_file: str | Path | None = None,
) -> Policy:
    """ベースモデル + （任意）LoRA を読み、合法手に収まるまで生成する方針を返す。

    ``adapter_root`` は ``train_sft.py`` の ``output_dir``（その下に ``lora_adapter/`` と
    ``tokenizer/`` がある想定）。未学習のベースのみ試すときは ``None``。

    ``hf_debug`` が真のとき、生成テキストの抜粋・候補・採用理由を ``PolicyResult`` で返し、
    USI の ``info string`` として表示する。``hf_log_file`` があれば **同じ内容を ``info string`` 行として
    追記**し、続けて ``model_output_raw`` に省略なしの生成全文を書く。
    """
    _loader = _HfPolicyLoader(
        base_model=base_model,
        adapter_root=Path(adapter_root) if adapter_root else None,
        chat_template=chat_template,
        max_new_tokens=max_new_tokens,
        hf_debug=hf_debug,
        hf_raw_max_chars=hf_raw_max_chars,
        hf_log_file=Path(hf_log_file) if hf_log_file else None,
    )

    def policy(board: Board, legal: list[str]) -> str | PolicyResult:
        return _loader.predict(board, legal)

    return policy


class _HfPolicyLoader:
    """遅延ロード（初回 ``go`` でモデルを読み込む）。"""

    def __init__(
        self,
        *,
        base_model: str,
        adapter_root: Path | None,
        chat_template: str,
        max_new_tokens: int,
        hf_debug: bool,
        hf_raw_max_chars: int,
        hf_log_file: Path | None,
    ) -> None:
        self.base_model = base_model
        self.adapter_root = adapter_root
        self.chat_template = chat_template
        self.max_new_tokens = max_new_tokens
        self._hf_debug = hf_debug
        self._hf_raw_max_chars = hf_raw_max_chars
        self._hf_log_file = hf_log_file
        self._model = None
        self._tokenizer = None

    def _build_hf_info_lines(
        self,
        text: str,
        legal_set: set[str],
        candidates: list[str],
        picked: str | None,
    ) -> tuple[str, str, str]:
        raw_one_line = text.replace("\r", " ").replace("\n", " ")
        if len(raw_one_line) > self._hf_raw_max_chars:
            raw_one_line = raw_one_line[: self._hf_raw_max_chars] + "...(truncated)"
        cand_preview = candidates[:48]
        cand_suffix = ""
        if len(candidates) > 48:
            cand_suffix = f" ...(+{len(candidates) - 48} more)"
        cand_str = ",".join(cand_preview) + cand_suffix
        if picked is not None:
            reason = f"hf_result matched_first_legal pick={picked}"
        elif not candidates:
            reason = "hf_result fallback_first_legal reason=no_usi_tokens_in_model_output"
        else:
            in_legal = [c for c in candidates if c in legal_set]
            reason = (
                "hf_result fallback_first_legal reason=no_candidate_in_legal_set "
                f"candidates_in_legal={in_legal[:12]}"
            )
        return (
            f"hf_raw {raw_one_line}",
            f"hf_candidates_n={len(candidates)} {cand_str}",
            reason,
        )

    def _append_hf_log_file(
        self,
        *,
        board_moves: list[str],
        raw_full: str,
        info_lines: tuple[str, str, str],
    ) -> None:
        if self._hf_log_file is None:
            return
        path = self._hf_log_file
        path.parent.mkdir(parents=True, exist_ok=True)
        from datetime import UTC, datetime

        ts = datetime.now(UTC).isoformat()
        with path.open("a", encoding="utf-8") as f:
            f.write(f"--- {ts}\n")
            f.write(f"moves={board_moves!r}\n")
            for part in info_lines:
                f.write(f"info string {part}\n")
            f.write("\nmodel_output_raw:\n")
            f.write(raw_full)
            if not raw_full.endswith("\n"):
                f.write("\n")

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok_path = self.base_model
        if self.adapter_root is not None:
            tdir = self.adapter_root / "tokenizer"
            if tdir.is_dir():
                tok_path = str(tdir)

        tokenizer = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)

        try:
            from unsloth.chat_templates import get_chat_template

            tokenizer = get_chat_template(tokenizer, chat_template=self.chat_template)
        except ImportError:
            logger.warning(
                "unsloth が無いため tokenizer の chat_template をそのまま使います。"
                "学習時と推論時でテンプレートが一致しているか確認してください。"
            )

        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        base = AutoModelForCausalLM.from_pretrained(
            self.base_model,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True,
        )
        if self.adapter_root is not None:
            lora = self.adapter_root / "lora_adapter"
            if not lora.is_dir():
                msg = f"LoRA が見つかりません: {lora}"
                raise FileNotFoundError(msg)
            model = PeftModel.from_pretrained(base, str(lora))
        else:
            model = base
        model.eval()
        self._model = model
        self._tokenizer = tokenizer

    def predict(self, board: Board, legal: list[str]) -> str | PolicyResult:
        import torch

        self._ensure_loaded()
        assert self._tokenizer is not None and self._model is not None
        tokenizer = self._tokenizer
        model = self._model

        moves_usi = board_to_moves_usi(board)
        user = moves_to_user_prompt(moves_usi)
        messages = [{"role": "user", "content": user}]
        legal_set = set(legal)

        enc = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        if torch.cuda.is_available():
            enc = {k: v.cuda() for k, v in enc.items()}

        with torch.inference_mode():
            out = model.generate(
                **enc,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=getattr(tokenizer, "pad_token_id", None)
                or getattr(tokenizer, "eos_token_id", None),
            )
        # 新規生成部分のみデコード
        in_len = enc["input_ids"].shape[1]
        text = tokenizer.decode(out[0, in_len:], skip_special_tokens=True)

        candidates = parse_usi_moves_from_text(text)
        picked = pick_first_legal(candidates, legal_set)
        move = picked if picked is not None else sorted(legal)[0]
        if picked is None:
            logger.warning("モデル出力から合法手を特定できませんでした: %s", text[:200])

        need_extras = self._hf_debug or self._hf_log_file is not None
        info_lines: tuple[str, str, str] | None = None
        if need_extras:
            info_lines = self._build_hf_info_lines(text, legal_set, candidates, picked)

        if self._hf_log_file is not None and info_lines is not None:
            self._append_hf_log_file(
                board_moves=moves_usi,
                raw_full=text,
                info_lines=info_lines,
            )

        if not self._hf_debug:
            return move
        assert info_lines is not None
        return PolicyResult(move, info_lines)

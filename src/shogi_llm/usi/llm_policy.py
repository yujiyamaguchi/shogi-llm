"""Hugging Face + LoRA による指し手方針（GPU 推奨）。train_sft で保存した出力ディレクトリを渡す。"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

from shogi_llm.training.dataset import moves_to_user_prompt
from shogi_llm.usi.engine import Policy, parse_usi_moves_from_text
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
) -> Policy:
    """ベースモデル + （任意）LoRA を読み、合法手に収まるまで生成する方針を返す。

    ``adapter_root`` は ``train_sft.py`` の ``output_dir``（その下に ``lora_adapter/`` と
    ``tokenizer/`` がある想定）。未学習のベースのみ試すときは ``None``。
    """
    _loader = _HfPolicyLoader(
        base_model=base_model,
        adapter_root=Path(adapter_root) if adapter_root else None,
        chat_template=chat_template,
        max_new_tokens=max_new_tokens,
    )

    def policy(board: Board, legal: list[str]) -> str:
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
    ) -> None:
        self.base_model = base_model
        self.adapter_root = adapter_root
        self.chat_template = chat_template
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._tokenizer = None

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

    def predict(self, board: Board, legal: list[str]) -> str:
        import torch

        self._ensure_loaded()
        assert self._tokenizer is not None and self._model is not None
        tokenizer = self._tokenizer
        model = self._model

        user = moves_to_user_prompt(board_to_moves_usi(board))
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
        if picked is not None:
            return picked
        logger.warning("モデル出力から合法手を特定できませんでした: %s", text[:200])
        return sorted(legal)[0]

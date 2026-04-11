#!/usr/bin/env python3
"""ShogiGUI 向け USI（標準入出力）。既定は合法手モック（先頭の一手）。"""

from __future__ import annotations

import argparse

from shogi_llm.usi.engine import run_usi_loop


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="ShogiLLM-Mock", help="エンジン表示名")
    p.add_argument("--author", default="shogi-llm")
    p.add_argument(
        "--policy",
        choices=("mock", "hf"),
        default="mock",
        help="mock: 辞書順最初の合法手 / hf: ベース+LoRA 生成（--train 相当の依存が必要）",
    )
    p.add_argument(
        "--base-model",
        default=None,
        help="policy=hf のとき必須（Hugging Face のモデル ID）",
    )
    p.add_argument(
        "--adapter",
        default=None,
        help="policy=hf のとき: train_sft の output_dir（lora_adapter/ と tokenizer/ を含む）",
    )
    p.add_argument(
        "--chat-template",
        default="gemma-4",
        help="policy=hf かつ Unsloth 利用時のチャットテンプレート ID",
    )
    p.add_argument(
        "--max-new-tokens",
        type=int,
        default=64,
        help="policy=hf の生成トークン上限",
    )
    args = p.parse_args()

    policy = None
    if args.policy == "hf":
        if not args.base_model:
            p.error("--policy hf では --base-model が必要です")
        from shogi_llm.usi.llm_policy import make_hf_policy

        policy = make_hf_policy(
            args.base_model,
            args.adapter,
            chat_template=args.chat_template,
            max_new_tokens=args.max_new_tokens,
        )
        if args.name == "ShogiLLM-Mock":
            args.name = "ShogiLLM-HF"

    run_usi_loop(name=args.name, author=args.author, policy=policy)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Unsloth による教師ありファインチューニング（LoRA）。

CUDA GPU が必須: Unsloth はアクセラレータなしでは import 時に失敗します。

OOM 時の目安（configs/train.yaml のコメントも参照）:
  FP8 + LoRA を優先し、足りなければ load_in_4bit: true と load_in_fp8: false で QLoRA を検討。
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import yaml

from shogi_llm.training.dataset import record_to_conversation


def _load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def _build_text_dataset(tokenizer, ds, chat_template: str):
    from unsloth.chat_templates import get_chat_template

    tokenizer = get_chat_template(tokenizer, chat_template=chat_template)

    def formatting_prompts_func(examples: dict[str, list]) -> dict[str, list[str]]:
        texts = []
        for conv in examples["conversations"]:
            t = tokenizer.apply_chat_template(
                conv,
                tokenize=False,
                add_generation_prompt=False,
            )
            if t.startswith("<bos>"):
                t = t.removeprefix("<bos>")
            texts.append(t)
        return {"text": texts}

    def rows_to_convos(batch: dict[str, list]) -> dict[str, list]:
        convs = []
        n = len(batch["next_move"])
        for i in range(n):
            row = {k: batch[k][i] for k in batch}
            convs.append(record_to_conversation(row))
        return {"conversations": convs}

    ds = ds.map(rows_to_convos, batched=True)
    ds = ds.map(formatting_prompts_func, batched=True)
    return ds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=Path("configs/train.yaml"))
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="設定の smoke_max_steps だけ実行（パイプライン確認用）",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="設定とデータセット読み込みのみ（Unsloth は import しない）",
    )
    args = ap.parse_args()
    cfg = _load_config(args.config)

    ds_path = Path(cfg["dataset_path"])
    if not ds_path.exists():
        msg = (
            f"データセットが見つかりません: {ds_path}。"
            "先に scripts/book_to_jsonl.py を実行してください。"
        )
        raise FileNotFoundError(msg)
    from datasets import Dataset  # noqa: PLC0415

    text = ds_path.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    raw = Dataset.from_list(rows)

    if args.dry_run:
        print(f"dry-run OK: {len(raw)} 行を {ds_path} から読み込み")
        return

    # Unsloth は GPU 必須
    from trl import SFTConfig, SFTTrainer  # noqa: PLC0415
    from unsloth import FastModel  # noqa: PLC0415
    from unsloth.chat_templates import train_on_responses_only  # noqa: PLC0415

    model_name = cfg.get("llm_model_name") or cfg.get("model_name")
    if not model_name:
        raise KeyError("設定に llm_model_name（または互換の model_name）が必要です。")
    max_seq_length = int(cfg["max_seq_length"])
    load_in_4bit = bool(cfg.get("load_in_4bit", False))
    load_in_16bit = bool(cfg.get("load_in_16bit", False))
    load_in_fp8 = cfg.get("load_in_fp8", False)
    chat_template = str(cfg.get("chat_template", "gemma-4"))

    model, tokenizer = FastModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=load_in_4bit,
        load_in_16bit=load_in_16bit,
        load_in_fp8=load_in_fp8,
        full_finetuning=False,
    )

    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=int(cfg["lora_r"]),
        lora_alpha=int(cfg["lora_alpha"]),
        lora_dropout=0,
        bias="none",
        random_state=3407,
    )

    train_ds = _build_text_dataset(tokenizer, raw, chat_template)

    max_steps = int(os.environ.get("SMOKE_STEPS", cfg.get("smoke_max_steps", 5)))
    train_kwargs: dict[str, Any] = {
        "learning_rate": float(cfg["learning_rate"]),
        "per_device_train_batch_size": int(cfg["per_device_train_batch_size"]),
        "gradient_accumulation_steps": int(cfg["gradient_accumulation_steps"]),
        "warmup_ratio": float(cfg["warmup_ratio"]),
        "max_grad_norm": float(cfg["max_grad_norm"]),
        "logging_steps": int(cfg["logging_steps"]),
        "save_steps": int(cfg["save_steps"]),
        "max_length": max_seq_length,
        "optim": "adamw_8bit",
        "weight_decay": 0.01,
        "lr_scheduler_type": "cosine",
        "seed": 3407,
        "report_to": "none",
        "output_dir": str(cfg["output_dir"]),
        "dataset_text_field": "text",
    }
    if args.smoke:
        train_kwargs["max_steps"] = max_steps
    else:
        train_kwargs["num_train_epochs"] = float(cfg["num_train_epochs"])

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        args=SFTConfig(**train_kwargs),
    )

    inst = str(cfg.get("train_instruction_part", "<|turn>user\n"))
    resp = str(cfg.get("train_response_part", "<|turn>model\n"))
    trainer = train_on_responses_only(
        trainer,
        instruction_part=inst,
        response_part=resp,
    )

    trainer.train()
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out / "lora_adapter"))
    tokenizer.save_pretrained(str(out / "tokenizer"))
    print(f"LoRA アダプタを保存しました: {out}")


if __name__ == "__main__":
    main()

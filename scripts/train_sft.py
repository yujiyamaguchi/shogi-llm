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
import resource
import subprocess
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import yaml
from datasets import Dataset

from shogi_llm.training.dataset import record_to_conversation


def _load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def _count_jsonl_rows(path: Path) -> int:
    count = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                count += 1
    return count


def _load_jsonl_dataset(path: Path, *, max_rows: int | None = None):
    """Load JSONL while keeping memory usage bounded."""
    if max_rows is not None:
        # smoke など小規模読み込みは従来どおり Python 側で十分軽い。
        rows: list[dict[str, Any]] = []
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                rows.append(
                    {
                        "moves": row.get("moves") or [],
                        "next_move": row["next_move"],
                    }
                )
                if len(rows) >= max_rows:
                    break
        return Dataset.from_list(rows)

    # full train はジェネレータ経由で必要列のみ Arrow 化する。
    # 元 JSONL の追加列（position_type/meta など）があっても安全。
    def _iter_rows() -> Iterator[dict[str, Any]]:
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                yield {
                    "moves": row.get("moves") or [],
                    "next_move": row["next_move"],
                }

    return Dataset.from_generator(_iter_rows)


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


def _log_diag(stage: str, *, enabled: bool) -> None:
    """Print lightweight diagnostics for stage-wise crash isolation."""
    if not enabled:
        return
    usage_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mib = usage_kib / 1024.0
    print(f"[diag] stage={stage} pid={os.getpid()} maxrss_mib={rss_mib:.1f}")
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=3,
        ).strip()
        if out:
            first = out.splitlines()[0]
            used, total, util = [x.strip() for x in first.split(",")]
            print(f"[diag] gpu_mem_mib={used}/{total} gpu_util={util}%")
    except Exception:
        print("[diag] gpu=unavailable")


@contextmanager
def _force_datasets_single_proc():
    """Temporarily force Hugging Face datasets map/filter to num_proc=1."""
    from datasets.arrow_dataset import Dataset

    orig_map = Dataset.map
    orig_filter = Dataset.filter

    def _map_single(self, *args, **kwargs):
        kwargs["num_proc"] = 1
        return orig_map(self, *args, **kwargs)

    def _filter_single(self, *args, **kwargs):
        kwargs["num_proc"] = 1
        return orig_filter(self, *args, **kwargs)

    Dataset.map = _map_single
    Dataset.filter = _filter_single
    try:
        yield
    finally:
        Dataset.map = orig_map
        Dataset.filter = orig_filter


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=Path("configs/train.yaml"))
    ap.add_argument(
        "--max-samples",
        type=int,
        help="学習データの先頭 N 行だけ使う（短時間試行用）",
    )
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
    ap.add_argument(
        "--diag-stage",
        choices=("full", "preproc", "load", "train"),
        default="full",
        help=(
            "診断用: preproc=前処理まで, load=モデルロードまで, "
            "train=学習直前まで, full=通常実行"
        ),
    )
    args = ap.parse_args()
    cfg = _load_config(args.config)
    diag_enabled = args.diag_stage != "full" or os.environ.get("TRAIN_SFT_DIAG") == "1"

    ds_path = Path(cfg["dataset_path"])
    if not ds_path.exists():
        msg = (
            f"データセットが見つかりません: {ds_path}。"
            "先に scripts/book_to_jsonl.py または scripts/csa_to_jsonl.py を実行してください。"
        )
        raise FileNotFoundError(msg)
    if args.dry_run:
        n_rows = _count_jsonl_rows(ds_path)
        print(f"dry-run OK: {n_rows} 行を {ds_path} から読み込み")
        return

    # Unsloth は GPU 必須。import 順は Unsloth の推奨どおり（最適化のため trl より先）。
    from unsloth import FastModel  # noqa: PLC0415
    from unsloth.chat_templates import train_on_responses_only  # noqa: PLC0415
    from trl import SFTConfig, SFTTrainer  # noqa: PLC0415

    model_name = cfg.get("llm_model_name") or cfg.get("model_name")
    if not model_name:
        raise KeyError("設定に llm_model_name（または互換の model_name）が必要です。")
    max_seq_length = int(cfg["max_seq_length"])
    load_in_4bit = bool(cfg.get("load_in_4bit", False))
    load_in_16bit = bool(cfg.get("load_in_16bit", False))
    load_in_fp8 = cfg.get("load_in_fp8", False)
    chat_template = str(cfg.get("chat_template", "gemma-4"))
    smoke_max_steps = int(os.environ.get("SMOKE_STEPS", cfg.get("smoke_max_steps", 5)))
    raw_limit = args.max_samples if args.max_samples is not None else cfg.get("max_train_samples")
    raw_limit = int(raw_limit) if raw_limit is not None else None

    # smoke は最小件数だけ前処理して、WSL メモリ使用量の急増を防ぐ。
    if args.smoke:
        bs = int(cfg["per_device_train_batch_size"])
        ga = int(cfg["gradient_accumulation_steps"])
        smoke_rows = max(64, smoke_max_steps * bs * ga * 2)
        raw_limit = smoke_rows if raw_limit is None else min(raw_limit, smoke_rows)
        print(f"smoke mode: 前処理対象を {smoke_rows} 行に制限")

    raw = _load_jsonl_dataset(ds_path, max_rows=raw_limit)
    _log_diag("dataset_loaded", enabled=diag_enabled)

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
    _log_diag("model_loaded", enabled=diag_enabled)
    if args.diag_stage == "load":
        print("[diag] stop at load stage")
        return

    train_ds = _build_text_dataset(tokenizer, raw, chat_template)
    _log_diag("preproc_done", enabled=diag_enabled)
    if args.diag_stage == "preproc":
        print("[diag] stop at preproc stage")
        return

    train_kwargs: dict[str, Any] = {
        "learning_rate": float(cfg["learning_rate"]),
        "per_device_train_batch_size": int(cfg["per_device_train_batch_size"]),
        "gradient_accumulation_steps": int(cfg["gradient_accumulation_steps"]),
        "dataset_num_proc": int(cfg.get("dataset_num_proc", 2)),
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
    if "warmup_steps" in cfg:
        train_kwargs["warmup_steps"] = int(cfg["warmup_steps"])
    elif "warmup_ratio" in cfg:
        train_kwargs["warmup_ratio"] = float(cfg["warmup_ratio"])
    if args.smoke:
        train_kwargs["max_steps"] = smoke_max_steps
    else:
        config_max_steps = cfg.get("max_steps")
        if config_max_steps is not None:
            train_kwargs["max_steps"] = int(config_max_steps)
        else:
            train_kwargs["num_train_epochs"] = float(cfg["num_train_epochs"])

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        args=SFTConfig(**train_kwargs),
    )
    _log_diag("trainer_ready", enabled=diag_enabled)
    if args.diag_stage == "train":
        print("[diag] stop at train stage")
        return

    inst = str(cfg.get("train_instruction_part", "<|turn>user\n"))
    resp = str(cfg.get("train_response_part", "<|turn>model\n"))
    # train_on_responses_only 内部で map/filter が高並列になると
    # WSL が不安定になることがあるため、この区間だけ num_proc=1 を強制。
    with _force_datasets_single_proc():
        trainer = train_on_responses_only(
            trainer,
            instruction_part=inst,
            response_part=resp,
        )
    _log_diag("before_train", enabled=diag_enabled)

    trainer.train()
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out / "lora_adapter"))
    tokenizer.save_pretrained(str(out / "tokenizer"))
    print(f"LoRA アダプタを保存しました: {out}")


if __name__ == "__main__":
    main()

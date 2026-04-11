"""任意: Hugging Face + LoRA による方針（GPU）。通常は import しない。"""

from __future__ import annotations

# 将来: ベース + PEFT、USI 局面からのチャットプロンプト、生成後に
# pick_first_legal(parse_usi_moves_from_text(...), legal_set) で合法手に絞る。


def make_hf_policy(_base_model: str, _adapter_dir: str | None = None):
    """HF バックエンドの方針ファクトリ（未実装）。学習済み重みを載せるときに実装する。"""
    raise NotImplementedError(
        "Hugging Face のベースモデル + LoRA を読み込み、生成と合法手フィルタを実装してください。"
    )

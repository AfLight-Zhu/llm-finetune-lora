"""LoRA 配置工厂与环境探测（重点：秩、目标模块、学习率如何选）。"""

from __future__ import annotations

import importlib.util

from ..config import Settings
from ..models import LoRAConfig


class LoRAConfigFactory:
    """按数据规模给出 LoRA 默认配置，并可由 Settings 覆盖。"""

    @staticmethod
    def recommend(dataset_size: int) -> LoRAConfig:
        """基于样本量的启发式推荐（经验区间，非绝对规则）。"""
        if dataset_size < 500:
            return LoRAConfig(
                rank=8,
                alpha=16,
                dropout=0.1,
                target_modules=["q_proj", "v_proj"],
                learning_rate=1e-4,
                warmup_ratio=0.05,
            )
        if dataset_size < 5000:
            return LoRAConfig(
                rank=16,
                alpha=32,
                dropout=0.05,
                target_modules=["q_proj", "v_proj"],
                learning_rate=2e-4,
                warmup_ratio=0.03,
            )
        return LoRAConfig(
            rank=32,
            alpha=64,
            dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            learning_rate=2e-4,
            warmup_ratio=0.03,
        )

    @staticmethod
    def from_settings(settings: Settings) -> LoRAConfig:
        """从全局配置构造 LoRA 配置。"""
        return LoRAConfig(
            rank=settings.lora_rank,
            alpha=settings.lora_alpha,
            dropout=settings.lora_dropout,
            target_modules=settings.target_modules_list(),
            learning_rate=settings.learning_rate,
            num_epochs=settings.num_epochs,
            batch_size=settings.batch_size,
            warmup_ratio=settings.warmup_ratio,
            weight_decay=settings.weight_decay,
        )


def check_environment() -> dict[str, bool]:
    """探测真实训练所需的可选依赖是否已安装。"""
    return {
        name: importlib.util.find_spec(name) is not None
        for name in ("torch", "transformers", "peft", "datasets", "accelerate")
    }

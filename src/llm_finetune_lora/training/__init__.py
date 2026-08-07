"""训练层：LoRA 配置建议与 SFT 训练（dry-run 默认，真实依赖可选）。"""

from .lora import LoRAConfigFactory, check_environment
from .trainer import SFTTrainer

__all__ = ["LoRAConfigFactory", "SFTTrainer", "check_environment"]

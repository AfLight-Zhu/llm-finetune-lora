"""配置模块：从环境变量读取并校验，非法配置启动即报错（fail fast）。"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """微调流程配置，环境变量前缀 ``LLM_FT_``。"""

    model_config = SettingsConfigDict(
        env_prefix="LLM_FT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    base_model: str = Field(default="Qwen/Qwen2.5-7B-Instruct", description="基础模型 ID（dry-run 不下载）")
    data_dir: str = Field(default="examples/data", description="数据目录")
    train_file: str = Field(default="examples/data/sft_demo.jsonl", description="原始指令数据 JSONL")
    eval_ratio: float = Field(default=0.1, ge=0.0, lt=0.5, description="验证集比例")
    test_ratio: float = Field(default=0.1, ge=0.0, lt=0.5, description="测试集比例")
    seed: int = Field(default=42, description="随机种子（保证可复现）")

    max_length: int = Field(default=1024, ge=64, description="最大序列长度（token 数近似）")
    min_quality_score: float = Field(default=0.6, ge=0.0, le=1.0, description="质量分门槛 0-1")

    lora_rank: int = Field(default=16, ge=1, le=256, description="LoRA 秩 r")
    lora_alpha: int = Field(default=32, ge=1, description="LoRA 缩放 alpha")
    lora_dropout: float = Field(default=0.05, ge=0.0, le=1.0, description="LoRA dropout")
    target_modules: str = Field(default="q_proj,v_proj", description="逗号分隔的目标模块")
    learning_rate: float = Field(default=2e-4, gt=0.0, lt=1.0, description="学习率")

    num_epochs: int = Field(default=3, ge=1, le=100, description="训练轮数")
    batch_size: int = Field(default=2, ge=1, description="批大小")
    warmup_ratio: float = Field(default=0.03, ge=0.0, le=0.5, description="warmup 比例")
    weight_decay: float = Field(default=0.0, ge=0.0, description="权重衰减")

    dry_run: bool = Field(default=True, description="true=不加载模型/不训练，离线可跑")
    output_dir: str = Field(default="outputs/demo-run", description="输出目录")

    @field_validator("target_modules")
    @classmethod
    def _validate_modules(cls, value: str) -> str:
        modules = [item.strip() for item in value.split(",") if item.strip()]
        if not modules:
            raise ValueError("target_modules 不能为空")
        return ",".join(modules)

    @model_validator(mode="after")
    def _validate_ratios(self) -> Settings:
        if self.eval_ratio + self.test_ratio >= 1.0:
            raise ValueError("eval_ratio + test_ratio 必须小于 1.0")
        return self

    def target_modules_list(self) -> list[str]:
        """返回目标模块名列表。"""
        return [item.strip() for item in self.target_modules.split(",") if item.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """返回进程级单例配置。"""
    return Settings()

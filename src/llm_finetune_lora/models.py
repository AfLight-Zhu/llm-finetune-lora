"""核心数据模型（pydantic v2）与配置对象。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator


class InstructionPair(BaseModel):
    """一条指令微调样本（instruction / input / response 三元组）。"""

    instruction: str
    input: str = ""
    response: str
    source: str = "demo"

    @model_validator(mode="after")
    def _not_blank(self) -> InstructionPair:
        if not self.instruction.strip():
            raise ValueError("instruction 不能为空")
        if not self.response.strip():
            raise ValueError("response 不能为空")
        return self

    @property
    def normalized_text(self) -> str:
        """用于去重的规范化文本（去空白、统一小写）。"""
        return f"{self.instruction.strip()}|{self.input.strip()}|{self.response.strip()}".lower()

    @property
    def approx_tokens(self) -> int:
        """近似 token 数：中文按字数、英文按 4 字符≈1 token 粗估。"""
        text = f"{self.instruction}{self.input}{self.response}"
        chinese = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        other = len(text) - chinese
        return chinese + other // 4


class QualityReport(BaseModel):
    """数据清洗统计报告。"""

    total: int = 0
    kept: int = 0
    dropped: dict[str, int] = Field(default_factory=dict)

    @property
    def keep_rate(self) -> float:
        """保留率；无输入时为 0。"""
        return self.kept / self.total if self.total else 0.0


class DatasetSplit(BaseModel):
    """确定性切分后的数据集。"""

    train: list[InstructionPair] = Field(default_factory=list)
    validation: list[InstructionPair] = Field(default_factory=list)
    test: list[InstructionPair] = Field(default_factory=list)

    @property
    def total(self) -> int:
        """样本总数。"""
        return len(self.train) + len(self.validation) + len(self.test)


class LoRAConfig(BaseModel):
    """LoRA 超参配置（对应 peft.LoraConfig 的核心字段）。"""

    rank: int = Field(default=16, ge=1, le=256)
    alpha: int = Field(default=32, ge=1)
    dropout: float = Field(default=0.05, ge=0.0, le=1.0)
    target_modules: list[str] = Field(default_factory=lambda: ["q_proj", "v_proj"])
    learning_rate: float = Field(default=2e-4, gt=0.0)
    num_epochs: int = Field(default=3, ge=1)
    batch_size: int = Field(default=2, ge=1)
    warmup_ratio: float = Field(default=0.03, ge=0.0, le=0.5)
    weight_decay: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def _check_alpha_rank(self) -> LoRAConfig:
        if self.alpha < self.rank:
            raise ValueError("lora_alpha 不应小于 rank（缩放系数 alpha/rank 建议 >= 1）")
        return self

    def advice(self, dataset_size: int) -> list[str]:
        """基于样本量给出选型与防遗忘建议。"""
        tips: list[str] = []
        if dataset_size < 500 and self.rank > 8:
            tips.append("样本量较小（<500），建议降低 rank 至 8 以内以减少过拟合")
        if dataset_size > 5000 and self.rank < 16:
            tips.append("样本量充足（>5000），可尝试 rank 16-64 提升容量")
        if self.learning_rate > 5e-4:
            tips.append("学习率偏高，LoRA 常用 1e-4 ~ 3e-4；过高易灾难性遗忘")
        if self.warmup_ratio == 0.0:
            tips.append("建议设置 warmup_ratio≈0.03 稳定前期训练")
        if self.dropout < 0.05:
            tips.append("可适度提高 dropout（0.05-0.1）抑制小样本过拟合")
        if not tips:
            tips.append("当前配置处于常见推荐区间（rank 16 / alpha 32 / lr 2e-4）")
        return tips

    def to_peft_kwargs(self) -> dict[str, Any]:
        """导出 peft.LoraConfig 关键字参数（真实训练模式使用）。"""
        return {
            "r": self.rank,
            "lora_alpha": self.alpha,
            "lora_dropout": self.dropout,
            "target_modules": list(self.target_modules),
            "bias": "none",
            "task_type": "CAUSAL_LM",
        }


class TrainingReport(BaseModel):
    """训练结果摘要（dry-run 也产出，用于验证配置与流程）。"""

    mode: str
    base_model: str
    dataset_size: int
    total_steps: int
    losses: list[float] = Field(default_factory=list)
    output_dir: str = ""
    notes: list[str] = Field(default_factory=list)


class EvalMetrics(BaseModel):
    """评测指标（示例/demo 数据需显式标注）。"""

    sample_count: int
    exact_match: float = 0.0
    char_f1: float = 0.0
    rouge_l: float = 0.0
    note: str = "示例/demo 数据，非真实模型评测"


class ExportPlan(BaseModel):
    """权重合并与导出计划（dry-run 不写真实权重）。"""

    base_model: str
    adapter_dir: str
    output_dir: str
    files: list[str] = Field(default_factory=list)
    dry_run: bool = True
    notes: list[str] = Field(default_factory=list)

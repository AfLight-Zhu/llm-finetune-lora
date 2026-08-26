"""端到端微调流水线：数据加载 → 清洗去重 → 切分 → 模板 → LoRA 训练 → 导出计划。"""

from __future__ import annotations

from pydantic import BaseModel, Field

from ..config import Settings
from ..core.selection import SelectionAdvisor, SelectionInput, SelectionResult
from ..data.cleaner import DataCleaner
from ..data.loader import load_jsonl
from ..data.splitter import split_dataset
from ..data.template import TemplateStyle, build_examples
from ..errors import QualityError
from ..inference.merger import WeightMerger
from ..models import ExportPlan, QualityReport, TrainingReport
from ..training.lora import LoRAConfigFactory
from ..training.trainer import SFTTrainer


class PipelineResult(BaseModel):
    """一次流水线运行的完整产物摘要。"""

    data_report: QualityReport
    split_sizes: dict[str, int] = Field(default_factory=dict)
    template_style: str = "alpaca"
    lora_rank: int = 0
    lora_target_modules: list[str] = Field(default_factory=list)
    training: TrainingReport
    export_plan: ExportPlan
    selection: SelectionResult | None = None


class FineTunePipeline:
    """把各层模块编排为可复现的流水线；默认 dry-run 离线运行。"""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()

    def run(
        self,
        *,
        style: TemplateStyle = "alpaca",
        selection_input: SelectionInput | None = None,
    ) -> PipelineResult:
        """执行完整流水线。"""
        pairs = load_jsonl(self.settings.train_file)
        cleaner = DataCleaner(
            max_length=self.settings.max_length,
            min_quality_score=self.settings.min_quality_score,
        )
        cleaned, report = cleaner.clean(pairs)
        if not cleaned:
            raise QualityError("清洗后无可用样本，请检查数据质量与 min_quality_score")

        split = split_dataset(
            cleaned,
            eval_ratio=self.settings.eval_ratio,
            test_ratio=self.settings.test_ratio,
            seed=self.settings.seed,
        )
        train_examples = build_examples(split.train, style)
        lora_config = LoRAConfigFactory.from_settings(self.settings)
        training = SFTTrainer(lora_config, self.settings).train(
            train_examples, dry_run=self.settings.dry_run
        )
        export_plan = WeightMerger(self.settings).plan()
        selection = SelectionAdvisor().advise(selection_input) if selection_input is not None else None

        return PipelineResult(
            data_report=report,
            split_sizes={
                "train": len(split.train),
                "validation": len(split.validation),
                "test": len(split.test),
            },
            template_style=style,
            lora_rank=lora_config.rank,
            lora_target_modules=list(lora_config.target_modules),
            training=training,
            export_plan=export_plan,
            selection=selection,
        )

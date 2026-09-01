"""端到端流水线与导出/推理 dry-run 测试。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm_finetune_lora.api.pipeline import FineTunePipeline, PipelineResult
from llm_finetune_lora.config import Settings
from llm_finetune_lora.core.selection import SelectionInput
from llm_finetune_lora.errors import MissingOptionalDependencyError, QualityError
from llm_finetune_lora.inference.merger import WeightMerger
from llm_finetune_lora.inference.predictor import Predictor
from llm_finetune_lora.models import InstructionPair
from llm_finetune_lora.training.lora import check_environment


def test_pipeline_end_to_end_dry_run(settings: Settings) -> None:
    result = FineTunePipeline(settings).run()
    assert isinstance(result, PipelineResult)
    assert result.data_report.total == 24
    assert result.data_report.kept == 21
    assert result.split_sizes == {"train": 17, "validation": 2, "test": 2}
    assert result.training.mode == "dry-run"
    assert result.training.dataset_size == 17
    assert result.training.total_steps == 18  # ceil(17/2) * 2 epochs
    assert result.export_plan.dry_run is True
    assert result.selection is None


def test_pipeline_with_selection_and_style(settings: Settings) -> None:
    result = FineTunePipeline(settings).run(
        style="chatml",
        selection_input=SelectionInput(knowledge_freshness=9, data_size=100),
    )
    assert result.template_style == "chatml"
    assert result.selection is not None
    assert result.selection.recommendation == "rag"


def test_pipeline_raises_when_no_clean_sample(tmp_path: Path) -> None:
    dirty = tmp_path / "dirty.jsonl"
    rows = [
        {"instruction": "请总结", "response": "好的。"},
        {"instruction": "请总结", "response": "TODO 待补充完整回答内容。"},
    ]
    dirty.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")
    settings = Settings(train_file=str(dirty), dry_run=True)
    with pytest.raises(QualityError):
        FineTunePipeline(settings).run()


def test_merger_plan_and_dry_run(settings: Settings) -> None:
    merger = WeightMerger(settings)
    plan = merger.plan("outputs/demo/adapter")
    assert plan.dry_run is True
    assert plan.adapter_dir == "outputs/demo/adapter"
    assert "model.safetensors" in plan.files
    assert any("dry-run" in note for note in plan.notes)

    same = merger.merge(dry_run=True)
    assert same.dry_run is True
    assert same.base_model == settings.base_model


def test_merger_real_requires_deps(settings: Settings) -> None:
    if check_environment()["peft"] and check_environment()["transformers"]:
        pytest.skip("训练库已安装，跳过缺失依赖分支")
    with pytest.raises(MissingOptionalDependencyError):
        WeightMerger(settings).merge(dry_run=False)


def test_predictor_dry_run(settings: Settings) -> None:
    pair = InstructionPair(instruction="请总结本周转化率变化。", response="示例回答足够长。")
    answer = Predictor(settings).predict(pair)
    assert answer.startswith("[dry-run 示例回答]")
    assert "请总结本周转化率变化" in answer


def test_predictor_real_requires_deps(settings: Settings) -> None:
    if check_environment()["peft"] and check_environment()["transformers"]:
        pytest.skip("训练库已安装，跳过缺失依赖分支")
    pair = InstructionPair(instruction="请解释概念。", response="示例回答足够长。")
    with pytest.raises(MissingOptionalDependencyError):
        Predictor(settings).predict(pair, dry_run=False)

"""LoRA 配置建议与 SFT 训练（dry-run）测试。"""

from __future__ import annotations

import pytest

from llm_finetune_lora.config import Settings
from llm_finetune_lora.errors import MissingOptionalDependencyError, TrainingError
from llm_finetune_lora.models import LoRAConfig, TrainingReport
from llm_finetune_lora.training.lora import LoRAConfigFactory, check_environment
from llm_finetune_lora.training.trainer import SFTTrainer


def test_recommend_scales_with_dataset_size() -> None:
    small = LoRAConfigFactory.recommend(100)
    medium = LoRAConfigFactory.recommend(2000)
    large = LoRAConfigFactory.recommend(20000)
    assert small.rank == 8 and medium.rank == 16 and large.rank == 32
    assert small.learning_rate <= medium.learning_rate
    assert "o_proj" in large.target_modules


def test_from_settings_overrides_defaults(settings: Settings) -> None:
    config = LoRAConfigFactory.from_settings(settings)
    assert config.rank == 16
    assert config.alpha == 32
    assert config.target_modules == ["q_proj", "v_proj"]
    assert config.num_epochs == 2


def test_advice_flags_small_data_and_high_lr() -> None:
    tips = LoRAConfig(rank=32, alpha=64, learning_rate=1e-3).advice(dataset_size=100)
    joined = " ".join(tips)
    assert "降低 rank" in joined
    assert "学习率偏高" in joined


def test_advice_accepts_recommended_region() -> None:
    tips = LoRAConfig(rank=16, alpha=32, learning_rate=2e-4, dropout=0.05, warmup_ratio=0.03).advice(2000)
    assert any("常见推荐区间" in tip for tip in tips)


def test_check_environment_shape() -> None:
    env = check_environment()
    assert set(env) == {"torch", "transformers", "peft", "datasets", "accelerate"}
    assert all(isinstance(flag, bool) for flag in env.values())


def test_dry_run_training_report(settings: Settings) -> None:
    examples = [{"prompt": f"prompt-{i}", "completion": f"completion-{i}"} for i in range(5)]
    config = LoRAConfigFactory.from_settings(settings)
    report = SFTTrainer(config, settings).train(examples)
    assert isinstance(report, TrainingReport)
    assert report.mode == "dry-run"
    assert report.dataset_size == 5
    # steps_per_epoch = ceil(5/2) = 3, epochs = 2 -> 6 steps
    assert report.total_steps == 6
    assert len(report.losses) == 6
    assert report.losses[0] > report.losses[-1]
    assert any("dry-run" in note for note in report.notes)
    assert any("示例/demo 数据" in note for note in report.notes)


def test_training_empty_examples_raises(settings: Settings) -> None:
    config = LoRAConfigFactory.from_settings(settings)
    with pytest.raises(TrainingError):
        SFTTrainer(config, settings).train([])


def test_real_training_without_deps_raises(settings: Settings) -> None:
    if check_environment()["transformers"] and check_environment()["peft"]:
        pytest.skip("训练库已安装，跳过缺失依赖分支")
    config = LoRAConfigFactory.from_settings(settings)
    with pytest.raises(MissingOptionalDependencyError):
        SFTTrainer(config, settings).train([{"prompt": "p", "completion": "c"}], dry_run=False)

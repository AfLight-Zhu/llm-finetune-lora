"""pytest 公共 fixture：全部本地数据与 dry-run，无 GPU / 网络 / 训练库依赖。"""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_finetune_lora.config import Settings
from llm_finetune_lora.models import InstructionPair

DEMO_DATA = Path(__file__).resolve().parents[1] / "examples" / "data" / "sft_demo.jsonl"


@pytest.fixture
def demo_data_path() -> str:
    """示例指令数据集路径。"""
    return str(DEMO_DATA)


@pytest.fixture
def settings(demo_data_path: str) -> Settings:
    """指向示例数据的 dry-run 配置。"""
    return Settings(
        train_file=demo_data_path,
        max_length=1024,
        min_quality_score=0.6,
        dry_run=True,
        lora_rank=16,
        lora_alpha=32,
        num_epochs=2,
        batch_size=2,
    )


@pytest.fixture
def sample_pairs() -> list[InstructionPair]:
    """若干高质量中文指令样本。"""
    return [
        InstructionPair(
            instruction="请解释什么是数据倾斜。",
            input="",
            response="数据倾斜指部分分区的数据量远高于其他分区，导致少数任务拖慢整体作业进度。",
        ),
        InstructionPair(
            instruction="请把用户反馈归类为物流或质量问题。",
            input="快递三天没更新物流信息。",
            response="归类：物流问题。理由是反馈集中在快递轨迹停滞，属于履约链路异常。",
        ),
        InstructionPair(
            instruction="请总结本周转化率变化。",
            input="转化率从 3.1% 升至 4.2%。",
            response="本周转化率明显提升，建议继续观察客单价与退款率等护栏指标。",
        ),
    ]

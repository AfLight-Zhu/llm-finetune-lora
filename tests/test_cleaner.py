"""数据清洗测试：去重、长度/占位符/质量过滤与统计报告。"""

from __future__ import annotations

import pytest

from llm_finetune_lora.data.cleaner import DataCleaner
from llm_finetune_lora.data.loader import load_jsonl
from llm_finetune_lora.models import InstructionPair


def _good(i: int = 0) -> InstructionPair:
    return InstructionPair(
        instruction=f"请总结第 {i} 条用户反馈并说明理由。",
        response=f"结论：第 {i} 条反馈反映发货时效问题，建议核查物流节点并同步用户。",
    )


def test_cleaner_rejects_invalid_config() -> None:
    with pytest.raises(ValueError):
        DataCleaner(max_length=10)
    with pytest.raises(ValueError):
        DataCleaner(min_quality_score=1.5)


def test_dedup_removes_exact_and_normalized_duplicates() -> None:
    base = _good(1)
    dup = InstructionPair(
        instruction="  " + base.instruction + "  ",
        response="  " + base.response + " ",
    )
    cleaned, report = DataCleaner().clean([base, dup, _good(2)])
    assert len(cleaned) == 2
    assert report.dropped.get("duplicate") == 1
    assert report.total == 3 and report.kept == 2


def test_too_long_and_too_short_dropped() -> None:
    long_response = "很长的回答内容" * 50
    short = InstructionPair(instruction="请给出结论", response="好的。")
    long_pair = InstructionPair(instruction="请给出结论", response=long_response)
    cleaned, report = DataCleaner(max_length=200).clean([short, long_pair, _good()])
    assert len(cleaned) == 1
    assert report.dropped.get("too_long") == 1
    assert report.dropped.get("too_short_response") == 1


def test_placeholder_dropped() -> None:
    placeholder = InstructionPair(
        instruction="请总结本季度增长原因。",
        response="TODO 这里待补充详细的归因分析内容。",
    )
    cleaned, report = DataCleaner().clean([placeholder, _good()])
    assert len(cleaned) == 1
    assert report.dropped.get("placeholder") == 1


def test_low_quality_score_dropped() -> None:
    weak = InstructionPair(instruction="是什么", response="这是一个没有动作词的普通回答内容。")
    cleaner = DataCleaner(min_quality_score=0.6)
    assert cleaner.score(weak) < 0.6
    cleaned, report = cleaner.clean([weak])
    assert cleaned == []
    assert report.dropped.get("low_quality") == 1


def test_score_is_bounded_and_orders_quality() -> None:
    cleaner = DataCleaner(min_quality_score=0.6)
    good_score = cleaner.score(_good())
    weak = InstructionPair(instruction="是什么", response="这是一个没有动作词的普通回答内容。")
    assert 0.0 <= cleaner.score(weak) < good_score <= 1.0


def test_clean_demo_dataset_statistics(demo_data_path: str) -> None:
    pairs = load_jsonl(demo_data_path)
    cleaned, report = DataCleaner(max_length=1024, min_quality_score=0.6).clean(pairs)
    assert report.total == 24
    assert report.kept == len(cleaned) == 21
    assert report.dropped == {"duplicate": 1, "too_short_response": 1, "placeholder": 1}
    assert report.keep_rate == pytest.approx(21 / 24)

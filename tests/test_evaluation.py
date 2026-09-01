"""评测指标测试：Exact Match、字符 F1、ROUGE-L 近似、基线对比与 loss 诊断。"""

from __future__ import annotations

import pytest

from llm_finetune_lora.errors import EvaluationError
from llm_finetune_lora.evaluation.metrics import (
    analyze_loss_curve,
    char_f1,
    compare_with_baseline,
    evaluate,
    exact_match,
    rouge_l,
)
from llm_finetune_lora.models import EvalMetrics


def test_exact_match_normalizes_whitespace_and_case() -> None:
    assert exact_match("  Hello   World ", "hello world") == 1.0
    assert exact_match("答案 A", "答案 B") == 0.0


def test_char_f1_bounds_and_identity() -> None:
    assert char_f1("数据治理", "数据治理") == pytest.approx(1.0)
    assert char_f1("abcd", "wxyz") == 0.0
    partial = char_f1("数据治理", "数据质量")
    assert 0.0 < partial < 1.0


def test_rouge_l_identity_and_partial() -> None:
    assert rouge_l("检索增强生成", "检索增强生成") == pytest.approx(1.0)
    partial = rouge_l("检索增强生成", "检索增强")
    assert 0.0 < partial < 1.0


def test_evaluate_aggregates_and_marks_demo() -> None:
    metrics = evaluate([("答案A", "答案A"), ("答案B", "答案C")])
    assert metrics.sample_count == 2
    assert metrics.exact_match == pytest.approx(0.5)
    assert metrics.char_f1 > 0.0
    assert "示例/demo" in metrics.note


def test_evaluate_empty_raises() -> None:
    with pytest.raises(EvaluationError):
        evaluate([])


def test_compare_with_baseline_deltas() -> None:
    before = EvalMetrics(sample_count=10, exact_match=0.2, char_f1=0.4, rouge_l=0.3)
    after = EvalMetrics(sample_count=10, exact_match=0.5, char_f1=0.7, rouge_l=0.6)
    deltas = compare_with_baseline(after, before)
    assert deltas["exact_match_delta"] == pytest.approx(0.3)
    assert deltas["char_f1_delta"] == pytest.approx(0.3)
    assert deltas["rouge_l_delta"] == pytest.approx(0.3)
    with pytest.raises(EvaluationError):
        compare_with_baseline(EvalMetrics(sample_count=0), before)


def test_loss_curve_diagnostics() -> None:
    healthy = analyze_loss_curve([2.5, 2.0, 1.5, 1.2, 1.0])
    assert healthy["is_decreasing"] is True and healthy["rebounded"] is False

    rising = analyze_loss_curve([1.0, 1.2, 1.4])
    assert rising["is_decreasing"] is False and "学习率" in str(rising["suggestion"])

    rebound = analyze_loss_curve([2.0, 1.0, 0.5, 0.9, 1.1])
    assert rebound["rebounded"] is True and "过拟合" in str(rebound["suggestion"])

    with pytest.raises(EvaluationError):
        analyze_loss_curve([1.0])

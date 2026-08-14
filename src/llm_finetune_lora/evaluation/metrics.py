"""评测指标：Exact Match、字符级 F1、ROUGE-L 近似与 loss 曲线诊断。"""

from __future__ import annotations

from ..errors import EvaluationError
from ..models import EvalMetrics


def _normalize(text: str) -> str:
    """统一空白与大小写，避免格式差异影响 EM。"""
    return " ".join(text.strip().split()).lower()


def exact_match(prediction: str, reference: str) -> float:
    """精确匹配：规范化后完全相等返回 1.0，否则 0.0。"""
    return 1.0 if _normalize(prediction) == _normalize(reference) else 0.0


def char_f1(prediction: str, reference: str) -> float:
    """字符级 unigram F1；适合中文短答案的粗粒度评估。"""
    pred_chars = list(_normalize(prediction).replace(" ", ""))
    ref_chars = list(_normalize(reference).replace(" ", ""))
    if not pred_chars or not ref_chars:
        return 0.0
    pred_set, ref_set = set(pred_chars), set(ref_chars)
    common = pred_set & ref_set
    precision = len(common) / len(pred_set)
    recall = len(common) / len(ref_set)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def _lcs_length(a: str, b: str) -> int:
    """最长公共子序列长度（动态规划）。"""
    previous = [0] * (len(b) + 1)
    for char_a in a:
        current = [0]
        for index, char_b in enumerate(b):
            current.append(previous[index] + 1 if char_a == char_b else max(previous[index + 1], current[index]))
        previous = current
    return previous[-1]


def rouge_l(prediction: str, reference: str) -> float:
    """基于 LCS 的 ROUGE-L F1 近似（字符级）。"""
    pred = _normalize(prediction).replace(" ", "")
    ref = _normalize(reference).replace(" ", "")
    if not pred or not ref:
        return 0.0
    lcs = _lcs_length(pred, ref)
    precision = lcs / len(pred)
    recall = lcs / len(ref)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def evaluate(pairs: list[tuple[str, str]]) -> EvalMetrics:
    """批量评测 (prediction, reference) 列表。"""
    if not pairs:
        raise EvaluationError("评测样本为空")
    count = len(pairs)
    return EvalMetrics(
        sample_count=count,
        exact_match=round(sum(exact_match(p, r) for p, r in pairs) / count, 4),
        char_f1=round(sum(char_f1(p, r) for p, r in pairs) / count, 4),
        rouge_l=round(sum(rouge_l(p, r) for p, r in pairs) / count, 4),
    )


def compare_with_baseline(after: EvalMetrics, before: EvalMetrics) -> dict[str, float]:
    """比较微调前后指标；数值来自评测输入，若用示例数据需上层标注。"""
    if after.sample_count == 0 or before.sample_count == 0:
        raise EvaluationError("评测样本数为 0，无法比较")
    return {
        "exact_match_delta": round(after.exact_match - before.exact_match, 4),
        "char_f1_delta": round(after.char_f1 - before.char_f1, 4),
        "rouge_l_delta": round(after.rouge_l - before.rouge_l, 4),
    }


def analyze_loss_curve(losses: list[float]) -> dict[str, object]:
    """诊断 loss 曲线：是否下降、是否震荡/过拟合。"""
    if len(losses) < 2:
        raise EvaluationError("loss 记录至少 2 条才能诊断")
    first, last, minimum = losses[0], losses[-1], min(losses)
    return {
        "first": first,
        "last": last,
        "min": minimum,
        "is_decreasing": last < first,
        "rebounded": last > minimum * 1.2,
        "suggestion": (
            "loss 未明显下降，检查学习率/数据质量"
            if last >= first
            else "loss 末段反弹，可能过拟合，建议早停或增大 dropout"
            if last > minimum * 1.2
            else "loss 平稳下降，训练正常"
        ),
    }

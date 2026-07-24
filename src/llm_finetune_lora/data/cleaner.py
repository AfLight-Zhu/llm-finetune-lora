"""数据清洗：长度过滤、占位符检测、近似去重与质量打分。

核心观点：高质量小数据集通常优于低质量大数据集；清洗规则必须可解释、可统计。
"""

from __future__ import annotations

from ..models import InstructionPair, QualityReport

_PLACEHOLDERS = ("todo", "待补充", "n/a", "undefined", "lorem ipsum", "xxx")
_ACTION_WORDS = ("请", "如何", "怎么", "总结", "生成", "分析", "解释", "列出", "判断")


class DataCleaner:
    """可配置的数据清洗器，返回清洗后样本与可追溯的丢弃统计。"""

    def __init__(self, max_length: int = 1024, min_quality_score: float = 0.6) -> None:
        if max_length < 64:
            raise ValueError("max_length 必须 >= 64")
        if not 0.0 <= min_quality_score <= 1.0:
            raise ValueError("min_quality_score 必须在 [0, 1]")
        self.max_length = max_length
        self.min_quality_score = min_quality_score

    def has_placeholder(self, pair: InstructionPair) -> bool:
        """检测未完成/占位内容（TODO、待补充等），此类样本直接判为无效。"""
        text = f"{pair.instruction} {pair.input} {pair.response}".lower()
        return any(marker in text for marker in _PLACEHOLDERS)

    def score(self, pair: InstructionPair) -> float:
        """质量分：长度合适 0.45 + 指令完整 0.25 + 动作明确 0.20（最高 0.90）。"""
        score = 0.0
        if 10 <= len(pair.response.strip()) <= 2000:
            score += 0.45
        if len(pair.instruction.strip()) >= 4:
            score += 0.25
        if any(word in pair.instruction for word in _ACTION_WORDS):
            score += 0.20
        return round(score, 4)

    def clean(self, pairs: list[InstructionPair]) -> tuple[list[InstructionPair], QualityReport]:
        """执行清洗；返回保留样本与统计报告。"""
        report = QualityReport(total=len(pairs))
        kept: list[InstructionPair] = []
        seen: set[str] = set()

        for pair in pairs:
            if pair.approx_tokens > self.max_length:
                report.dropped["too_long"] = report.dropped.get("too_long", 0) + 1
                continue
            if len(pair.response.strip()) < 10:
                report.dropped["too_short_response"] = report.dropped.get("too_short_response", 0) + 1
                continue
            if self.has_placeholder(pair):
                report.dropped["placeholder"] = report.dropped.get("placeholder", 0) + 1
                continue
            if pair.normalized_text in seen:
                report.dropped["duplicate"] = report.dropped.get("duplicate", 0) + 1
                continue
            if self.score(pair) < self.min_quality_score:
                report.dropped["low_quality"] = report.dropped.get("low_quality", 0) + 1
                continue
            seen.add(pair.normalized_text)
            kept.append(pair)

        report.kept = len(kept)
        return kept, report

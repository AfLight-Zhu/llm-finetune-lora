"""RAG vs 微调选型顾问测试。"""

from __future__ import annotations

from llm_finetune_lora.core.selection import SelectionAdvisor, SelectionInput


def test_high_freshness_prefers_rag() -> None:
    result = SelectionAdvisor().advise(
        SelectionInput(knowledge_freshness=10, domain_terminology=2, data_size=50)
    )
    assert result.recommendation == "rag"
    assert result.rag_score > result.finetune_score
    assert any("时效性" in reason for reason in result.reasons)


def test_large_curated_data_and_terminology_prefers_finetune() -> None:
    result = SelectionAdvisor().advise(
        SelectionInput(
            knowledge_freshness=1,
            domain_terminology=9,
            data_size=5000,
            task_type="classification",
            latency_sensitive=True,
        )
    )
    assert result.recommendation == "finetune"
    assert result.finetune_score > result.rag_score
    assert any("样本充足" in reason for reason in result.reasons)
    assert any("延迟敏感" in reason for reason in result.reasons)


def test_balanced_requirements_lead_to_hybrid() -> None:
    result = SelectionAdvisor().advise(
        SelectionInput(
            knowledge_freshness=7,
            domain_terminology=6,
            reasoning_complexity=8,
            data_size=800,
        )
    )
    assert result.recommendation == "hybrid"
    assert any("RAG 负责事实" in reason for reason in result.reasons)


def test_privacy_note_and_defaults() -> None:
    result = SelectionAdvisor().advise(SelectionInput(privacy_sensitive=True))
    assert any("隐私" in reason for reason in result.reasons)
    assert "启发式" in result.note
    assert result.recommendation in {"rag", "finetune", "hybrid"}

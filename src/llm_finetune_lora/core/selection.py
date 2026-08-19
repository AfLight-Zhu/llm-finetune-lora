"""RAG vs 微调选型顾问。

不是替业务拍板，而是把“该看哪些维度”显式化：知识时效性、领域术语/风格一致性、
样本量、任务类型、延迟与隐私。输出可解释的打分与建议，便于和业务方对齐。
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SelectionInput(BaseModel):
    """选型输入维度（0-10 打分，可由业务访谈得到）。"""

    knowledge_freshness: int = Field(default=0, ge=0, le=10, description="知识时效性要求（越高越依赖实时检索）")
    domain_terminology: int = Field(default=0, ge=0, le=10, description="领域术语/表达风格一致性要求")
    reasoning_complexity: int = Field(default=0, ge=0, le=10, description="多步推理复杂度")
    data_size: int = Field(default=0, ge=0, description="可用高质量标注样本数")
    privacy_sensitive: bool = Field(default=False, description="数据是否强隐私/需本地部署")
    latency_sensitive: bool = Field(default=False, description="是否对响应延迟敏感")
    task_type: Literal["classification", "extraction", "generation", "reasoning"] = Field(
        default="generation", description="任务类型"
    )


class SelectionResult(BaseModel):
    """选型建议与解释。"""

    recommendation: Literal["rag", "finetune", "hybrid"]
    rag_score: float
    finetune_score: float
    reasons: list[str] = Field(default_factory=list)
    note: str = "规则启发式建议，需结合业务与离线评测验证，不构成绝对结论"


class SelectionAdvisor:
    """规则启发式选型器，输出可解释理由。"""

    def advise(self, request: SelectionInput) -> SelectionResult:
        """计算 RAG/微调得分并给出建议。"""
        rag = 0.0
        finetune = 0.0
        reasons: list[str] = []

        if request.knowledge_freshness >= 6:
            rag += request.knowledge_freshness * 0.6
            reasons.append("知识时效性高：需要频繁更新事实，RAG 检索实时文档更合适")
        else:
            rag += request.knowledge_freshness * 0.3

        if request.domain_terminology >= 6:
            finetune += request.domain_terminology * 0.5
            reasons.append("领域术语/风格一致性要求高：微调能内化格式与用词习惯")
        else:
            finetune += request.domain_terminology * 0.3

        if request.data_size >= 1000:
            finetune += 3.0
            reasons.append(f"样本充足（{request.data_size} 条）：具备 SFT/LoRA 的条件")
        elif request.data_size >= 200:
            finetune += 1.5
            reasons.append(f"样本中等（{request.data_size} 条）：可先试 LoRA 小秩微调并做基线评测")
        else:
            rag += 1.0
            reasons.append("高质量样本不足：先把 RAG 做起来，同时沉淀标注数据")

        if request.task_type in ("classification", "extraction"):
            finetune += 2.0
            reasons.append(f"任务类型为 {request.task_type}：输出空间固定，微调收益通常更直接")
        elif request.task_type == "reasoning":
            rag += 1.0
            reasons.append("任务偏多步推理：检索增强提供事实依据，必要时叠加微调")

        if request.reasoning_complexity >= 7:
            rag += 1.5
            reasons.append("推理复杂度高：需外部事实与工具支撑，单靠参数记忆不可靠")

        if request.latency_sensitive:
            finetune += 1.5
            reasons.append("延迟敏感：微调可缩短 prompt、减少检索往返")

        if request.privacy_sensitive:
            reasons.append("隐私敏感：两种方案都应优先本地/私有化部署，微调权重更易离线管理")

        gap = rag - finetune
        if gap >= 2.0:
            recommendation: Literal["rag", "finetune", "hybrid"] = "rag"
        elif -gap >= 2.0:
            recommendation = "finetune"
        else:
            recommendation = "hybrid"
            reasons.append("两类需求并存：建议 RAG 负责事实、微调负责风格/结构化输出")

        return SelectionResult(
            recommendation=recommendation,
            rag_score=round(rag, 2),
            finetune_score=round(finetune, 2),
            reasons=reasons,
        )

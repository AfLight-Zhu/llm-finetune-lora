"""核心决策层：RAG / 微调 / 混合方案选型顾问。"""

from .selection import SelectionAdvisor, SelectionInput, SelectionResult

__all__ = ["SelectionAdvisor", "SelectionInput", "SelectionResult"]

"""推理示例：dry-run 模式返回可预期的占位回答，真实模式待接入本地模型。"""

from __future__ import annotations

from ..config import Settings
from ..data.template import render_prompt
from ..errors import MissingOptionalDependencyError
from ..models import InstructionPair


class Predictor:
    """统一推理入口；dry-run 不加载权重，便于测试评测链路。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def predict(self, pair: InstructionPair, *, style: str = "alpaca", dry_run: bool = True) -> str:
        """根据指令生成回答；dry-run 返回占位文本（示例数据）。"""
        prompt = render_prompt(pair, style)  # type: ignore[arg-type]
        if not prompt.strip():
            raise ValueError("prompt 不能为空")
        if dry_run:
            return f"[dry-run 示例回答] 针对“{pair.instruction[:20]}”的占位响应"
        try:
            from peft import PeftModel  # noqa: F401
            from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: F401
        except ImportError as exc:
            raise MissingOptionalDependencyError(f"真实推理需要 peft/transformers/torch：{exc}") from exc
        raise MissingOptionalDependencyError("真实推理路径需接入已合并权重，当前仓库仅提供 dry-run 示例")

"""指令模板：把 instruction/input/response 渲染为训练用的 prompt/completion。"""

from __future__ import annotations

from typing import Literal

from ..errors import TemplateError
from ..models import InstructionPair

TemplateStyle = Literal["alpaca", "chatml", "simple"]

_ALPACA_PROMPT = (
    "Below is an instruction that describes a task. Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Input:\n{input}\n\n"
    "### Response:\n"
)
_CHATML_PROMPT = "<|im_start|>user\n{instruction}{input_block}<|im_end|>\n<|im_start|>assistant\n"
_SIMPLE_PROMPT = "指令：{instruction}\n输入：{input}\n回答："


def render_prompt(pair: InstructionPair, style: TemplateStyle = "alpaca") -> str:
    """根据模板风格渲染 prompt 部分。"""
    if style == "alpaca":
        return _ALPACA_PROMPT.format(instruction=pair.instruction.strip(), input=pair.input.strip())
    if style == "chatml":
        input_block = f"\n\n{pair.input.strip()}" if pair.input.strip() else ""
        return _CHATML_PROMPT.format(instruction=pair.instruction.strip(), input_block=input_block)
    if style == "simple":
        return _SIMPLE_PROMPT.format(instruction=pair.instruction.strip(), input=pair.input.strip())
    raise TemplateError(f"未知模板风格：{style}")


def render_example(
    pair: InstructionPair,
    style: TemplateStyle = "alpaca",
) -> dict[str, str]:
    """渲染单条训练样本（prompt + completion）。"""
    return {"prompt": render_prompt(pair, style), "completion": pair.response.strip()}


def build_examples(
    pairs: list[InstructionPair],
    style: TemplateStyle = "alpaca",
) -> list[dict[str, str]]:
    """批量渲染训练样本。"""
    return [render_example(pair, style) for pair in pairs]

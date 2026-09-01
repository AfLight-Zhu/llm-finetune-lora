"""类型化异常与核心模型测试。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from llm_finetune_lora.errors import (
    DataFormatError,
    FineTuneError,
    MissingOptionalDependencyError,
    QualityError,
)
from llm_finetune_lora.models import InstructionPair, LoRAConfig, QualityReport


def test_error_hierarchy_and_codes() -> None:
    assert issubclass(DataFormatError, FineTuneError)
    assert issubclass(QualityError, FineTuneError)
    assert DataFormatError("bad").code == "DATA_FORMAT"
    assert MissingOptionalDependencyError("x").code == "MISSING_DEPENDENCY"
    assert "[DATA_FORMAT]" in str(DataFormatError("bad"))


def test_instruction_pair_validation() -> None:
    pair = InstructionPair(instruction="请总结", response="这是一个足够长的回答内容。")
    assert pair.input == ""
    with pytest.raises(ValidationError):
        InstructionPair(instruction="  ", response="有效回答")
    with pytest.raises(ValidationError):
        InstructionPair(instruction="有效指令", response="")


def test_normalized_text_and_tokens() -> None:
    a = InstructionPair(instruction=" 请 总结 ", response=" 结论 ")
    b = InstructionPair(instruction="请 总结", response="结论")
    assert a.normalized_text == b.normalized_text
    assert a.approx_tokens > 0


def test_quality_report_keep_rate() -> None:
    report = QualityReport(total=10, kept=7, dropped={"duplicate": 3})
    assert report.keep_rate == 0.7
    assert QualityReport().keep_rate == 0.0


def test_lora_config_alpha_rank_constraint() -> None:
    with pytest.raises(ValidationError):
        LoRAConfig(rank=32, alpha=8)
    config = LoRAConfig(rank=16, alpha=32)
    kwargs = config.to_peft_kwargs()
    assert kwargs["r"] == 16
    assert kwargs["lora_alpha"] == 32
    assert kwargs["task_type"] == "CAUSAL_LM"

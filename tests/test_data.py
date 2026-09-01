"""数据层测试：加载、JSONL 容错、模板渲染与确定性切分。"""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_finetune_lora.data.loader import load_jsonl
from llm_finetune_lora.data.splitter import split_dataset
from llm_finetune_lora.data.template import build_examples, render_example, render_prompt
from llm_finetune_lora.errors import DataFormatError, TemplateError
from llm_finetune_lora.models import InstructionPair


def test_load_demo_jsonl(demo_data_path: str) -> None:
    pairs = load_jsonl(demo_data_path)
    assert len(pairs) == 24
    assert all(pair.instruction for pair in pairs)


def test_load_missing_file_raises() -> None:
    with pytest.raises(DataFormatError):
        load_jsonl("does/not/exist.jsonl")


def test_load_invalid_json_line_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text('{"instruction": "请回答", "response": "有效回答内容"}\nnot-json\n', encoding="utf-8")
    with pytest.raises(DataFormatError) as exc:
        load_jsonl(str(path))
    assert "第 2 行" in str(exc.value)


def test_load_wrong_suffix_raises(tmp_path: Path) -> None:
    path = tmp_path / "data.txt"
    path.write_text("", encoding="utf-8")
    with pytest.raises(DataFormatError):
        load_jsonl(str(path))


def test_render_prompt_styles() -> None:
    pair = InstructionPair(instruction="请解释概念", input="上下文", response="这是回答内容足够长")
    alpaca = render_prompt(pair, "alpaca")
    assert "### Instruction:" in alpaca and "上下文" in alpaca
    chatml = render_prompt(pair, "chatml")
    assert chatml.startswith("<|im_start|>user") and chatml.endswith("<|im_start|>assistant\n")
    simple = render_prompt(pair, "simple")
    assert simple.startswith("指令：请解释概念")

    example = render_example(pair, "alpaca")
    assert set(example) == {"prompt", "completion"}
    assert example["completion"] == pair.response


def test_unknown_template_raises() -> None:
    pair = InstructionPair(instruction="请解释", response="这是回答内容足够长")
    with pytest.raises(TemplateError):
        render_prompt(pair, "unknown")  # type: ignore[arg-type]


def test_build_examples_count(sample_pairs: list[InstructionPair]) -> None:
    examples = build_examples(sample_pairs, "chatml")
    assert len(examples) == len(sample_pairs)
    assert all("prompt" in item and "completion" in item for item in examples)


def test_split_is_deterministic_and_sized(sample_pairs: list[InstructionPair]) -> None:
    first = split_dataset(sample_pairs, eval_ratio=0.2, test_ratio=0.2, seed=7)
    second = split_dataset(sample_pairs, eval_ratio=0.2, test_ratio=0.2, seed=7)
    assert first.model_dump() == second.model_dump()
    assert len(first.train) + len(first.validation) + len(first.test) == len(sample_pairs)
    assert len(first.train) >= 1


def test_split_keeps_train_non_empty_when_tiny() -> None:
    pairs = [InstructionPair(instruction=f"请回答问题{i}", response=f"这是回答内容第{i}条足够长") for i in range(2)]
    split = split_dataset(pairs, eval_ratio=0.5, test_ratio=0.5, seed=1)
    assert len(split.train) >= 1
    assert split.total == len(pairs)


def test_split_empty_input() -> None:
    assert split_dataset([]).total == 0

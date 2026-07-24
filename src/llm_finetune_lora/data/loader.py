"""数据加载：从 JSONL 读取指令对并做严格字段校验。"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from ..errors import DataFormatError
from ..models import InstructionPair


def load_jsonl(path: str) -> list[InstructionPair]:
    """逐行加载 JSONL；任一行格式/字段非法即抛类型化异常。"""
    file_path = Path(path)
    if not file_path.exists():
        raise DataFormatError(f"数据文件不存在：{path}")
    if file_path.suffix.lower() != ".jsonl":
        raise DataFormatError(f"仅支持 .jsonl 文件：{path}")

    pairs: list[InstructionPair] = []
    for line_no, line in enumerate(file_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            raw = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise DataFormatError(f"第 {line_no} 行 JSON 解析失败：{exc}") from exc
        try:
            pairs.append(InstructionPair.model_validate(raw))
        except ValidationError as exc:
            raise DataFormatError(f"第 {line_no} 行字段校验失败：{exc}") from exc
    return pairs

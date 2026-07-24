"""数据层：加载、清洗去重、指令模板与数据集切分。"""

from .cleaner import DataCleaner
from .loader import load_jsonl
from .splitter import split_dataset
from .template import render_example, render_prompt

__all__ = ["DataCleaner", "load_jsonl", "render_example", "render_prompt", "split_dataset"]

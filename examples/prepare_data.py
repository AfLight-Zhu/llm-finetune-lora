"""示例 1：数据准备全流程（加载 → 清洗去重 → 切分 → 指令模板渲染）。

运行：python examples/prepare_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# 免安装直接运行：把 src/ 加入模块搜索路径（等价于 pip install -e .）
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_finetune_lora.config import Settings  # noqa: E402
from llm_finetune_lora.data.cleaner import DataCleaner  # noqa: E402
from llm_finetune_lora.data.loader import load_jsonl  # noqa: E402
from llm_finetune_lora.data.splitter import split_dataset  # noqa: E402
from llm_finetune_lora.data.template import build_examples  # noqa: E402


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    demo_file = project_root / "examples" / "data" / "sft_demo.jsonl"
    settings = Settings(train_file=str(demo_file))

    pairs = load_jsonl(settings.train_file)
    print(f"原始样本数: {len(pairs)}")

    cleaned, report = DataCleaner(
        max_length=settings.max_length,
        min_quality_score=settings.min_quality_score,
    ).clean(pairs)
    print(f"清洗后保留: {report.kept}（保留率 {report.keep_rate:.1%}）")
    print(f"丢弃统计: {report.dropped}")

    split = split_dataset(
        cleaned,
        eval_ratio=settings.eval_ratio,
        test_ratio=settings.test_ratio,
        seed=settings.seed,
    )
    print(f"切分: train={len(split.train)} validation={len(split.validation)} test={len(split.test)}")

    examples = build_examples(split.train, style="chatml")
    print(f"已渲染训练样本: {len(examples)} 条（chatml 模板）")
    print("样例 prompt 前 120 字符:")
    print(examples[0]["prompt"][:120].replace("\n", "\\n"))
    print("样例 completion:")
    print(examples[0]["completion"][:100])


if __name__ == "__main__":
    main()

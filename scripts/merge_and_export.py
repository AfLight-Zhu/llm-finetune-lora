"""权重合并与导出脚本：默认 dry-run 仅打印计划，真实合并需 --execute 且安装训练库。

运行：python scripts/merge_and_export.py
"""

from __future__ import annotations

import argparse
import json

from llm_finetune_lora.config import Settings
from llm_finetune_lora.errors import MissingOptionalDependencyError
from llm_finetune_lora.inference.merger import WeightMerger


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA 权重合并与导出")
    parser.add_argument("--adapter-dir", default=None, help="LoRA adapter 目录")
    parser.add_argument("--execute", action="store_true", help="真实执行合并（需安装 peft/transformers/torch）")
    args = parser.parse_args()

    settings = Settings()
    merger = WeightMerger(settings)
    try:
        plan = merger.merge(args.adapter_dir, dry_run=not args.execute)
    except MissingOptionalDependencyError as exc:
        print(f"无法执行真实合并：{exc}")
        print("已回退为 dry-run 计划输出。")
        plan = merger.plan(args.adapter_dir)
    print(json.dumps(plan.model_dump(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

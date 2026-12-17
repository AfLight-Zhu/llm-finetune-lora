"""示例 2：端到端 dry-run 流水线 + 选型建议 + 示例评测（无 GPU / 无网络）。

运行：python examples/dry_run_pipeline.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# 免安装直接运行：把 src/ 加入模块搜索路径（等价于 pip install -e .）
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_finetune_lora import FineTunePipeline, SelectionInput, Settings  # noqa: E402
from llm_finetune_lora.evaluation.metrics import (  # noqa: E402
    analyze_loss_curve,
    compare_with_baseline,
    evaluate,
)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    settings = Settings(train_file=str(project_root / "examples" / "data" / "sft_demo.jsonl"))

    selection_input = SelectionInput(
        knowledge_freshness=7,
        domain_terminology=8,
        data_size=settings_estimate(settings),
        latency_sensitive=True,
        task_type="extraction",
    )
    result = FineTunePipeline(settings).run(style="chatml", selection_input=selection_input)

    print("=== 1. 数据阶段 ===")
    print(f"total={result.data_report.total} kept={result.data_report.kept} dropped={result.data_report.dropped}")
    print(f"split={result.split_sizes} template={result.template_style}")

    print("\n=== 2. LoRA 配置 ===")
    print(f"rank={result.lora_rank} target_modules={result.lora_target_modules}")

    print("\n=== 3. 训练（dry-run，loss 为示例数据） ===")
    training = result.training
    print(f"mode={training.mode} steps={training.total_steps} losses[:5]={training.losses[:5]}")
    for note in training.notes:
        print(f"  - {note}")
    print(f"loss 曲线诊断: {analyze_loss_curve(training.losses)}")

    print("\n=== 4. 选型建议（启发式） ===")
    if result.selection:
        print(f"recommendation={result.selection.recommendation} rag={result.selection.rag_score} ft={result.selection.finetune_score}")
        for reason in result.selection.reasons:
            print(f"  - {reason}")

    print("\n=== 5. 评测对比（以下为示例/demo 数据，非真实模型结果） ===")
    before = evaluate([("物流问题", "物流问题"), ("质量问题", "质量问题"), ("服务问题", "物流问题")])
    after = evaluate([("物流问题", "物流问题"), ("质量问题", "质量问题"), ("服务问题", "服务问题")])
    print(f"before: {before.model_dump()}")
    print(f"after : {after.model_dump()}")
    print(f"delta : {compare_with_baseline(after, before)}")

    print("\n=== 6. 导出计划（dry-run） ===")
    print(result.export_plan.model_dump())


def settings_estimate(settings: Settings) -> int:
    """示例：仅用于选型演示的样本量占位（非真实统计）。"""
    return 320


if __name__ == "__main__":
    main()

"""评测脚本：对示例预测与参考答案计算指标并对比基线（示例/demo 数据）。

运行：python scripts/evaluate.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# 免安装直接运行：把 src/ 加入模块搜索路径（等价于 pip install -e .）
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_finetune_lora.evaluation.metrics import (  # noqa: E402
    compare_with_baseline,
    evaluate,
)

# 示例数据：仅用于演示指标计算口径，不代表任何真实模型效果
DEMO_BASELINE: list[tuple[str, str]] = [
    ("建议核查物流节点", "建议核查物流节点并同步用户"),
    ("归类为质量问题", "归类为质量问题"),
    ("转化率提升", "转化率提升但客单价需关注"),
    ("数据倾斜", "数据倾斜指分区数据量不均"),
]

DEMO_FINETUNED: list[tuple[str, str]] = [
    ("建议核查物流节点并同步用户", "建议核查物流节点并同步用户"),
    ("归类为质量问题", "归类为质量问题"),
    ("转化率提升但客单价需关注", "转化率提升但客单价需关注"),
    ("数据倾斜指分区数据量不均", "数据倾斜指分区数据量不均"),
]


def main() -> None:
    before = evaluate(DEMO_BASELINE)
    after = evaluate(DEMO_FINETUNED)
    print("基线（示例数据）:", before.model_dump())
    print("微调后（示例数据）:", after.model_dump())
    print("指标变化:", compare_with_baseline(after, before))
    print("说明：以上为示例/demo 数据，仅演示评测口径，非真实模型评测结果。")


if __name__ == "__main__":
    main()

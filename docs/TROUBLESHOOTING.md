# 常见问题排查

## Q1：`ModuleNotFoundError: No module named 'llm_finetune_lora'`

```bash
cd projects/llm-finetune-lora
pip install -e ".[dev]"
python -m pytest -q
```

`pyproject.toml` 已配置 `pythonpath = ["src"]`；独立脚本请 `pip install -e .` 或设置 `PYTHONPATH=src`。

## Q2：真实训练报 `MISSING_DEPENDENCY`

`transformers` / `peft` / `datasets` / `torch` 为可选依赖。测试和 dry-run 不需要它们。

```bash
pip install -e ".[train]"
```

若网络受限无法安装，保持 `LLM_FT_DRY_RUN=true` 即可跑通全部流程（dry-run 会明确提示未加载模型）。

## Q3：为什么 dry-run 也有 loss 数字？

dry-run 的 loss 是**确定性的示例/demo 曲线**（指数衰减 + 衰减振荡），用于验证配置与流程、演示 `analyze_loss_curve` 诊断逻辑，不代表真实训练结果。`TrainingReport.notes` 已显式标注。

## Q4：清洗后样本被大量丢弃

查看 `QualityReport.dropped` 的键定位原因：

- `duplicate`：规范化后 `instruction|input|response` 重复；
- `too_short_response`：回答不足 10 字符；
- `placeholder`：含 `TODO / 待补充 / N/A / undefined` 等占位；
- `too_long`：`approx_tokens > LLM_FT_MAX_LENGTH`；
- `low_quality`：质量分低于 `LLM_FT_MIN_QUALITY_SCORE`。

调整 `LLM_FT_MIN_QUALITY_SCORE` 或修复数据本身（优先修复数据）。

## Q5：`pipeline` 报 `QUALITY`（清洗后无可用样本）

说明输入全部被过滤，或文件为空。先跑 `python examples/prepare_data.py` 查看 `dropped` 分布，确认 JSONL 每行含 `instruction` 与 `response` 字段。

## Q6：`eval_ratio + test_ratio 必须小于 1.0`

`Settings` 校验要求两者之和 < 1，保证训练集非空。默认 0.1 + 0.1。

## Q7：`lora_alpha 不应小于 rank`

LoRA 缩放系数为 `alpha / rank`，小于 1 会导致更新幅度过小。保持 `alpha >= rank`（常见 alpha = 2 × rank）。

## Q8：如何判断微调后是否真的提升？

- 同一评测集、同一指标对比微调前后（`compare_with_baseline`）；
- 同时观察 loss 曲线是否收敛、是否末段反弹（`analyze_loss_curve`）；
- 补充通用能力回归评测，防止灾难性遗忘；
- 任何示例数字都必须标注为示例数据，真实结论以实际评测为准。

## Q9：Windows 中文路径/编码

所有读写均显式 `encoding="utf-8"`。终端乱码可先 `chcp 65001`。

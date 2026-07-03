# 变更记录

本项目遵循 [Semantic Versioning](https://semver.org/lang/zh-CN/)。

## 0.2.0 (2026-08-26)

- 新增 RAG / 微调 / 混合方案选型顾问（rule-based 打分 + 理由说明）。
- 新增评测模块：Exact Match、字符级 F1、ROUGE-L 近似与基线对比，明确标注示例数据。
- 新增权重合并与推理的 dry-run 导出计划，真实训练库为可选导入。

## 0.1.0 (2026-07-19)

- 初始化项目骨架、配置（环境变量 + pydantic 校验）与类型化异常体系。
- 实现数据加载、清洗去重、指令模板与数据集切分。
- 实现 LoRA 配置校验与 SFT 训练 dry-run 模式，离线可跑。

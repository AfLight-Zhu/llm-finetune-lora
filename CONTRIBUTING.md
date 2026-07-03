# 贡献指南

## 开发环境

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m pytest -q
```

## 约定

- 数据处理/模板/清洗逻辑必须有真实单元测试；训练与权重合并默认走 dry-run，不依赖 GPU。
- `transformers` / `peft` / `datasets` 为可选依赖，仅在真实训练模式下导入。
- 配置从环境变量读取，`.env.example` 仅保留占位值；禁止提交密钥或训练产物。
- 提交信息使用语义化前缀：`chore:` / `feat:` / `fix:` / `test:` / `docs:` / `ci:`。

"""SFT 训练器：默认 dry-run（离线可跑），真实模式按需惰性导入训练库。"""

from __future__ import annotations

import math
from pathlib import Path

from ..config import Settings
from ..errors import MissingOptionalDependencyError, TrainingError
from ..models import LoRAConfig, TrainingReport


class SFTTrainer:
    """监督微调训练入口；dry-run 不加载模型、不下载权重、不需要 GPU。"""

    def __init__(self, config: LoRAConfig, settings: Settings) -> None:
        self.config = config
        self.settings = settings

    def train(
        self,
        examples: list[dict[str, str]],
        *,
        dry_run: bool | None = None,
    ) -> TrainingReport:
        """执行训练；dry_run 为 None 时取全局配置。"""
        is_dry = self.settings.dry_run if dry_run is None else dry_run
        if not examples:
            raise TrainingError("训练数据为空，无法启动训练")
        if is_dry:
            return self._dry_run(examples)
        return self._train_real(examples)

    def _dry_run(self, examples: list[dict[str, str]]) -> TrainingReport:
        """生成确定性的示例 loss 曲线与配置回显，验证流程正确性。"""
        steps_per_epoch = max(1, math.ceil(len(examples) / self.config.batch_size))
        total_steps = steps_per_epoch * self.config.num_epochs
        losses = [
            round(
                2.6 * math.exp(-3.0 * (step + 1) / total_steps)
                + 0.05 * math.exp(-4.0 * step / total_steps) * math.sin(step),
                4,
            )
            for step in range(total_steps)
        ]
        notes = [
            "dry-run 模式：未加载模型权重，未执行真实梯度更新",
            "loss 曲线为示例/demo 数据，仅用于验证流程与配置",
            *self.config.advice(len(examples)),
        ]
        return TrainingReport(
            mode="dry-run",
            base_model=self.settings.base_model,
            dataset_size=len(examples),
            total_steps=total_steps,
            losses=losses,
            output_dir=self.settings.output_dir,
            notes=notes,
        )

    def _train_real(self, examples: list[dict[str, str]]) -> TrainingReport:
        """真实训练路径：惰性导入可选依赖，使用 peft + transformers Trainer。"""
        for name in ("torch", "transformers", "peft", "datasets"):
            try:
                __import__(name)
            except ImportError as exc:
                raise MissingOptionalDependencyError(
                    f"真实训练需要依赖 {name}，请先 pip install -e '.[train]'：{exc}"
                ) from exc

        from datasets import Dataset
        from peft import LoraConfig as PeftLoraConfig
        from peft import get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

        tokenizer = AutoTokenizer.from_pretrained(self.settings.base_model, trust_remote_code=False)
        records = [
            {
                "input_ids": tokenizer(
                    example["prompt"] + example["completion"],
                    truncation=True,
                    max_length=self.settings.max_length,
                )["input_ids"]
            }
            for example in examples
        ]
        dataset = Dataset.from_list(records)

        def collate(features: list[dict]) -> dict:
            padded = tokenizer.pad(features, padding=True, return_tensors="pt")
            labels = padded["input_ids"].clone()
            labels[labels == tokenizer.pad_token_id] = -100
            padded["labels"] = labels
            return padded

        model = AutoModelForCausalLM.from_pretrained(self.settings.base_model, trust_remote_code=False)
        peft_model = get_peft_model(model, PeftLoraConfig(**self.config.to_peft_kwargs()))
        args = TrainingArguments(
            output_dir=self.settings.output_dir,
            num_train_epochs=self.config.num_epochs,
            per_device_train_batch_size=self.config.batch_size,
            learning_rate=self.config.learning_rate,
            warmup_ratio=self.config.warmup_ratio,
            weight_decay=self.config.weight_decay,
            logging_steps=10,
            report_to=[],
        )
        trainer = Trainer(
            model=peft_model,
            args=args,
            train_dataset=dataset,
            data_collator=collate,
        )
        result = trainer.train()
        output = Path(self.settings.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        peft_model.save_pretrained(str(output))
        return TrainingReport(
            mode="real",
            base_model=self.settings.base_model,
            dataset_size=len(examples),
            total_steps=int(result.global_step),
            output_dir=str(output),
            notes=["真实训练完成，LoRA adapter 已保存"],
        )

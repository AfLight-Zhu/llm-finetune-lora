"""权重合并与导出：LoRA adapter 合并回基座模型（dry-run 仅生成计划）。"""

from __future__ import annotations

from pathlib import Path

from ..config import Settings
from ..errors import MergeError, MissingOptionalDependencyError
from ..models import ExportPlan


class WeightMerger:
    """把 LoRA adapter 合并到基座权重并导出，供 vLLM / llama.cpp 等部署。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def plan(self, adapter_dir: str | None = None) -> ExportPlan:
        """生成导出计划；dry-run 不读写任何权重。"""
        adapter = adapter_dir or str(Path(self.settings.output_dir) / "adapter")
        export_dir = str(Path(self.settings.output_dir) / "merged")
        return ExportPlan(
            base_model=self.settings.base_model,
            adapter_dir=adapter,
            output_dir=export_dir,
            files=["config.json", "tokenizer.json", "model.safetensors", "generation_config.json"],
            dry_run=True,
            notes=[
                "dry-run：仅生成合并/导出计划，未加载真实权重",
                "真实流程：merge_and_unload() 后 save_pretrained 导出合并权重",
            ],
        )

    def merge(self, adapter_dir: str | None = None, *, dry_run: bool = True) -> ExportPlan:
        """合并权重；dry_run=True 返回计划，False 惰性导入 peft/transformers 执行真实合并。"""
        plan = self.plan(adapter_dir)
        if dry_run:
            return plan
        try:
            import torch  # noqa: F401
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise MissingOptionalDependencyError(f"真实权重合并需要 peft/transformers/torch：{exc}") from exc

        if not Path(plan.adapter_dir).exists():
            raise MergeError(f"adapter 目录不存在：{plan.adapter_dir}")
        model = AutoModelForCausalLM.from_pretrained(plan.base_model, trust_remote_code=False)
        tokenizer = AutoTokenizer.from_pretrained(plan.base_model, trust_remote_code=False)
        merged = PeftModel.from_pretrained(model, plan.adapter_dir).merge_and_unload()
        output = Path(plan.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(output))
        tokenizer.save_pretrained(str(output))
        return plan.model_copy(update={"dry_run": False, "notes": ["真实合并完成"]})

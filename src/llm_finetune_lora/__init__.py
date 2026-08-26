"""llm-finetune-lora：LLM 领域微调（SFT + LoRA）实战工程。

导出高层入口；默认 dry-run，无需 GPU 或网络即可运行完整流程。
"""

from .api.pipeline import FineTunePipeline, PipelineResult
from .config import Settings
from .core.selection import SelectionAdvisor, SelectionInput, SelectionResult
from .models import InstructionPair, LoRAConfig

__version__ = "0.2.0"

__all__ = [
    "FineTunePipeline",
    "InstructionPair",
    "LoRAConfig",
    "PipelineResult",
    "SelectionAdvisor",
    "SelectionInput",
    "SelectionResult",
    "Settings",
    "__version__",
]

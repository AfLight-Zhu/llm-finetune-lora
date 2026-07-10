"""类型化异常体系。"""

from __future__ import annotations


class FineTuneError(Exception):
    """微调流程所有异常的基类。"""

    code = "INTERNAL"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message

    def __str__(self) -> str:
        return f"[{self.code}] {self.message}"


class ConfigurationError(FineTuneError):
    """配置缺失或非法。"""

    code = "CONFIG"


class DataFormatError(FineTuneError):
    """原始数据格式错误。"""

    code = "DATA_FORMAT"


class QualityError(FineTuneError):
    """数据质量不达标。"""

    code = "QUALITY"


class TemplateError(FineTuneError):
    """指令模板渲染失败。"""

    code = "TEMPLATE"


class TrainingError(FineTuneError):
    """训练过程错误。"""

    code = "TRAINING"


class MissingOptionalDependencyError(TrainingError):
    """真实训练所需的可选依赖未安装。"""

    code = "MISSING_DEPENDENCY"


class EvaluationError(FineTuneError):
    """评测过程错误。"""

    code = "EVALUATION"


class MergeError(FineTuneError):
    """权重合并/导出错误。"""

    code = "MERGE"

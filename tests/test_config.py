"""配置测试：默认值、环境变量覆盖与非法值快速失败。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from llm_finetune_lora.config import Settings


def test_default_settings_valid() -> None:
    settings = Settings()
    assert settings.dry_run is True
    assert settings.lora_rank >= 1
    assert 0.0 <= settings.eval_ratio < 0.5
    assert settings.target_modules_list() == ["q_proj", "v_proj"]


def test_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_FT_LORA_RANK", "8")
    monkeypatch.setenv("LLM_FT_TARGET_MODULES", "q_proj, k_proj , v_proj")
    monkeypatch.setenv("LLM_FT_DRY_RUN", "false")
    settings = Settings()
    assert settings.lora_rank == 8
    assert settings.target_modules_list() == ["q_proj", "k_proj", "v_proj"]
    assert settings.dry_run is False


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("lora_rank", 0),
        ("learning_rate", -0.1),
        ("eval_ratio", 0.6),
        ("min_quality_score", 1.5),
        ("max_length", 10),
        ("target_modules", " , "),
    ],
)
def test_invalid_settings_fail_fast(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        Settings(**{field: value})


def test_eval_plus_test_ratio_must_be_less_than_one() -> None:
    with pytest.raises(ValidationError):
        Settings(eval_ratio=0.4, test_ratio=0.7)

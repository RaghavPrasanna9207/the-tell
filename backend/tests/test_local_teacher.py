"""Tests for TEACHER_PROVIDER=transformers (the ZeroGPU Space's in-process
teacher) and the teacher_stage split in app/main.py. No model is loaded: the
generator is a stub registered the same way deploy/zerogpu/space_app.py
registers the real one."""

import pytest

from app import config, llm
from app.llm import LLMUnavailableError, generate_structured
from app.taxonomy import Analysis


@pytest.fixture
def local_teacher(monkeypatch):
    monkeypatch.setattr(config, "TEACHER_PROVIDER", "transformers")
    yield
    llm.register_local_generator(None)


def test_local_generator_output_is_validated_and_clamped(local_teacher):
    seen = {}

    def gen(messages, schema):
        seen["schema"] = schema
        seen["roles"] = [m["role"] for m in messages]
        return '{"detections": [{"technique": "isolation", "span": "x", "confidence": 1.4}]}'

    llm.register_local_generator(gen)
    parsed, generation = generate_structured(prompt="msg", schema=Analysis, system="sys")
    assert parsed.detections[0].confidence == 1.0
    assert generation.clamped_fields == ["detections.0.confidence"]
    assert seen["schema"] == Analysis.model_json_schema()
    assert seen["roles"] == ["system", "user"]


def test_missing_local_generator_is_a_503_not_a_crash(local_teacher):
    llm.register_local_generator(None)
    with pytest.raises(LLMUnavailableError):
        generate_structured(prompt="msg", schema=Analysis)


def test_teacher_stage_runs_both_layers(local_teacher):
    message = "This is CBI. Pay within 2 hours."

    def gen(messages, schema):
        if "detections" in schema.get("properties", {}):
            return '{"detections": [{"technique": "false_authority", "span": "This is CBI.", "confidence": 0.9}]}'
        return '{"purpose": "The badge is there to stop you from checking."}'

    llm.register_local_generator(gen)
    from app.main import teacher_stage

    result = teacher_stage(message)
    assert result.is_clean is False
    assert result.cards[0].span == "This is CBI."
    assert result.cards[0].technique.value == "false_authority"

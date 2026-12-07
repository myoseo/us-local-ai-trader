import json
from pathlib import Path

import pytest
from test_dora_pipeline import NOW, example

from training import pipeline, token_budget
from us_trader.decision_memory import atomic_json


def test_count_includes_chat_template_and_end_token_without_truncation():
    class Tokenizer:
        eos_token = "<eos>"

        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["add_generation_prompt"] and kwargs["enable_thinking"] is False
            assert "truncation" not in kwargs
            return [10, 11, 12, 13]

        def __call__(self, text, **kwargs):
            assert text == "검증된 정답<eos>" and kwargs == {"add_special_tokens": False}
            return {"input_ids": [20, 21, 22]}

    assert token_budget.token_counts({"prompt": [], "completion": "검증된 정답"}, Tokenizer()) == {
        "prompt": 4,
        "completion": 3,
        "total": 7,
    }


def test_generation_never_exceeds_sequence_or_response_budget():
    config = {
        "max_sequence_length": 3072,
        "max_new_tokens": 512,
        "long_response_max_new_tokens": 900,
    }
    assert token_budget.generation_budget(config, 2000, 100) == 512
    assert token_budget.generation_budget(config, 2000, 992) == 900
    assert token_budget.generation_budget(config, 2800, 100) == 272
    with pytest.raises(ValueError, match="예산"):
        token_budget.generation_budget(config, 3072, 100)


def test_budget_retains_exact_boundary_and_preserves_originals(tmp_path, monkeypatch):
    example(tmp_path, 1)
    example(tmp_path, 2)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*.json")}
    monkeypatch.setattr(
        token_budget,
        "measure_rows",
        lambda rows, policy, data_dir: [
            dict(prompt=2900, completion=172, total=3072),
            dict(prompt=2900, completion=173, total=3073),
        ],
    )
    result = pipeline.prepare(tmp_path, NOW)
    assert result["accepted_targets"] == 1
    assert result["token_summary"]["max_retained"] == 3072
    assert result["rejected_targets"][0]["tokens"] == 3073
    assert all(path.read_bytes() == content for path, content in before.items())
    assert result["status"] == "waiting_for_reviewed_data"


def test_answer_larger_than_generation_budget_is_deferred(tmp_path, monkeypatch):
    example(tmp_path, 1)
    example(tmp_path, 2)
    monkeypatch.setattr(
        token_budget,
        "measure_rows",
        lambda rows, policy, data_dir: [
            dict(prompt=100, completion=100, total=200),
            dict(prompt=100, completion=901, total=1001),
        ],
    )
    result = pipeline.prepare(tmp_path, NOW)
    assert result["accepted_targets"] == 1
    assert result["token_summary"]["excluded_response_limit"] == 1
    assert "정답 900토큰" in result["rejected_targets"][0]["reason"]


def test_policy_filtering_cannot_retrain_already_evaluated_subset(tmp_path, monkeypatch):
    from training.backend import adapter_hash

    example(tmp_path, 1)
    example(tmp_path, 2)
    example(tmp_path, 3)
    monkeypatch.setattr(
        token_budget,
        "measure_rows",
        lambda rows, policy, data_dir: [
            dict(prompt=1000, completion=100, total=1100) for _ in rows
        ],
    )
    first = pipeline.prepare(tmp_path, NOW)
    folder = Path(first["run_dir"])
    adapter = folder / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"test-only")
    atomic_json(
        folder / "evaluation.json",
        dict(
            status="candidate_evaluated",
            dataset_sha256=first["dataset_sha256"],
            optimizer_steps=1,
            adapter_sha256=adapter_hash(adapter),
        ),
    )
    before = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}
    monkeypatch.setattr(
        token_budget,
        "measure_rows",
        lambda rows, policy, data_dir: [
            dict(prompt=1000, completion=100, total=1100),
            dict(prompt=1000, completion=100, total=1100),
            dict(prompt=3000, completion=100, total=3100),
        ],
    )
    result = pipeline.prepare(tmp_path, NOW)
    assert result["status"] == "already_trained_data"
    assert result["current_selection"]["accepted_targets"] == 2
    assert result["requested_policy"]["training"]["max_sequence_length"] == 3072
    assert all(path.read_bytes() == content for path, content in before.items())
    target_path = sorted((tmp_path / "training/targets").glob("*.json"))[0]
    target = json.loads(target_path.read_text(encoding="utf-8"))
    target["corrected_response"]["proposals"][0]["reason"] = "새롭게 검증한 정답"
    atomic_json(target_path, target)
    updated = pipeline.prepare(tmp_path, NOW)
    assert updated["status"] == "ready"
    assert updated["dataset_sha256"] != first["dataset_sha256"]

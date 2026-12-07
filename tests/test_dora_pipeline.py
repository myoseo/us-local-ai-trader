from __future__ import annotations

import json
import tomllib
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from training.pipeline import (
    checked_target,
    digest,
    exclusive,
    prepare,
    request_digest,
    split_examples,
    validate_answer,
    verified_dataset,
)
from us_trader.decision_memory import DecisionMemory, atomic_json
from us_trader.domain import Plan

NOW = datetime(2026, 10, 30, 1, tzinfo=UTC)


@pytest.fixture(autouse=True)
def isolated_token_measurements(monkeypatch):
    # These are pipeline/provenance tests; real Qwen lengths are verified offline
    # against the production corpus, without downloading a model in unit tests.
    from training import token_budget

    monkeypatch.setattr(
        token_budget,
        "measure_rows",
        lambda rows, policy, data_dir: [
            dict(prompt=100, completion=100, total=200) for row in rows
        ],
    )


def example(tmp_path, number=1, *, mode="paper", enabled=True):
    memory = DecisionMemory(tmp_path)
    memory.prepare()
    analysis_id = f"{number:032x}"
    record_id = f"ABC-{analysis_id}"
    started = NOW - timedelta(days=4 - number)
    user = {"current_data": {"cash_usd": str(1000 + number), "positions": {}, "candidates": []}}
    trace = {
        "stage": "Plan",
        "symbols": ["ABC"],
        "request": {
            "model": "qwen3:8b",
            "messages": [
                {"role": "system", "content": "Use supplied data; return JSON."},
                {"role": "user", "content": json.dumps(user)},
            ],
            "format": Plan.model_json_schema(),
        },
    }
    source = {
        "record_id": record_id,
        "analysis_id": analysis_id,
        "symbol": "ABC",
        "mode": mode,
        "analysis_status": "ok",
        "trading_style": "swing",
        "recorded_at": started.isoformat(),
        "finished_at": (started + timedelta(minutes=1)).isoformat(),
        "requests": [trace],
    }
    atomic_json(memory.root / f"source_{record_id}.json", source)
    feedback = {
        "schema_version": 1,
        "record_id": record_id,
        "reviewed_at": (NOW - timedelta(hours=1)).isoformat(),
        "verdict": "sound",
        "assessment": "검증용 임시 평가",
        "lesson": "검증용 조건부 교훈",
        "outcome_status": "not_observed",
        "outcome_evidence": "",
        "enabled": enabled,
    }
    atomic_json(memory.feedback_dir / f"{record_id}.json", feedback)
    report = (tmp_path / f"review-{number}.md").resolve()
    report.write_text("임시 검사 자료; 실제 판단기록이 아님", encoding="utf-8")
    target = {
        "schema_version": 1,
        "record_id": record_id,
        "request_index": 0,
        "request_sha256": request_digest(trace),
        "reviewed_at": NOW.isoformat(),
        "corrected_response": {
            "proposals": [
                {
                    "symbol": "ABC",
                    "action": "hold",
                    "fraction": 0.0,
                    "reason": "자료 범위에서 보유",
                }
            ]
        },
        "decision_time_only": True,
        "original_input_only": True,
        "review_report": str(report),
    }
    atomic_json(tmp_path / "training" / "targets" / f"{record_id}.json", target)
    return memory, source, target


def test_feedback_and_source_are_bound_to_corrected_batch(tmp_path):
    memory, source, target = example(tmp_path)
    row = checked_target(target, memory, NOW)
    assert row["source_record_id"] == source["record_id"]
    assert json.loads(row["completion"])["proposals"][0]["action"] == "hold"
    assert row["provenance"][0]["source_sha256"] == digest(source)
    assert row["prompt"][1]["content"] == source["requests"][0]["request"]["messages"][1]["content"]
    assert "Required JSON schema" in row["prompt"][0]["content"]


@pytest.mark.parametrize(
    "mutation",
    ["hash", "future", "naive", "nonpointintime", "index", "demo", "disabled", "oversell"],
)
def test_invalid_training_targets_are_rejected(tmp_path, mutation):
    memory, _, target = example(
        tmp_path, mode="demo" if mutation == "demo" else "paper", enabled=mutation != "disabled"
    )
    if mutation == "hash":
        target["request_sha256"] = "wrong"
    elif mutation == "future":
        target["reviewed_at"] = (NOW + timedelta(seconds=1)).isoformat()
    elif mutation == "naive":
        target["reviewed_at"] = NOW.replace(tzinfo=None).isoformat()
    elif mutation == "nonpointintime":
        target["decision_time_only"] = False
    elif mutation == "index":
        target["request_index"] = -1
    elif mutation == "oversell":
        target["corrected_response"]["proposals"][0].update(action="sell", fraction=1.0)
    with pytest.raises(ValueError):
        checked_target(target, memory, NOW)


def test_every_symbol_in_shared_request_needs_its_own_review(tmp_path):
    memory, source, target = example(tmp_path)
    source["requests"][0]["symbols"].append("XYZ")
    atomic_json(memory.root / f"source_{source['record_id']}.json", source)
    target["request_sha256"] = request_digest(source["requests"][0])
    with pytest.raises(ValueError, match="원본 판단기록"):
        checked_target(target, memory, NOW)


def test_time_split_is_idempotent_and_detects_later_tampering(tmp_path):
    example(tmp_path, 1)
    example(tmp_path, 2)
    result = prepare(tmp_path, NOW)
    assert result["status"] == "ready"
    assert result["train_examples"] == result["validation_examples"] == 1
    assert prepare(tmp_path, NOW + timedelta(minutes=1)) == result
    folder = tmp_path / "training" / "runs" / result["dataset_sha256"][:20]
    _, train, validation = verified_dataset(folder)
    assert train[0]["recorded_at"] < validation[0]["recorded_at"]
    corrupted = json.loads((folder / "train.jsonl").read_text(encoding="utf-8"))
    corrupted["completion"] = '{"proposals":[]}'
    (folder / "train.jsonl").write_text(json.dumps(corrupted), encoding="utf-8")
    with pytest.raises(ValueError, match="준비 후 학습 자료"):
        verified_dataset(folder)


def test_disabled_feedback_after_preparation_invalidates_training(tmp_path):
    memory, source, _ = example(tmp_path, 1)
    example(tmp_path, 2)
    result = prepare(tmp_path, NOW)
    feedback_path = memory.feedback_dir / f"{source['record_id']}.json"
    feedback = json.loads(feedback_path.read_text(encoding="utf-8"))
    feedback["enabled"] = False
    atomic_json(feedback_path, feedback)
    with pytest.raises(ValueError, match="원본 또는 피드백"):
        verified_dataset(tmp_path / "training" / "runs" / result["dataset_sha256"][:20])


def test_archiving_reviewed_originals_preserves_prepared_dataset_and_targets(tmp_path):
    memory, source, target = example(tmp_path, 1)
    example(tmp_path, 2)
    before = checked_target(target, memory, NOW)
    result = prepare(tmp_path, NOW)
    folder = tmp_path / "training" / "runs" / result["dataset_sha256"][:20]
    dataset = verified_dataset(folder)
    cleanup = memory.cleanup_reviewed(NOW)
    assert len(cleanup["archived"]) == 2
    assert cleanup["failed"] == []
    assert memory.source(source["record_id"])
    assert checked_target(target, memory, NOW) == before
    assert verified_dataset(folder) == dataset


def test_empty_and_single_group_do_not_pretend_to_train(tmp_path):
    assert prepare(tmp_path, NOW)["status"] == "waiting_for_reviewed_data"
    example(tmp_path)
    result = prepare(tmp_path, NOW)
    assert result["status"] == "waiting_for_reviewed_data"
    assert result["train_examples"] == result["validation_examples"] == 0


def test_identical_inputs_cannot_leak_across_time_split(tmp_path):
    memory, _, target = example(tmp_path)
    first = checked_target(target, memory, NOW)
    second = deepcopy(first)
    second.update(analysis_id="another", recorded_at=NOW.isoformat())
    assert split_examples([first, second], 0.2) == ([], [])
    second["completion"] = '{"proposals":[]}'
    with pytest.raises(ValueError, match="서로 다른 정답"):
        split_examples([first, second], 0.2)


def test_changing_schedule_does_not_repeat_identical_training(tmp_path, monkeypatch):
    from training import pipeline

    example(tmp_path, 1)
    example(tmp_path, 2)
    first = prepare(tmp_path, NOW)
    policy = tmp_path / "policy.toml"
    original = pipeline.POLICY.read_text(encoding="utf-8")
    hour = tomllib.loads(original)["schedule"]["hour"]
    policy.write_text(
        original.replace(f"hour = {hour}", f"hour = {(hour + 1) % 24}"), encoding="utf-8"
    )
    monkeypatch.setattr(pipeline, "POLICY", policy)
    second = prepare(tmp_path, NOW)
    assert first["dataset_sha256"] == second["dataset_sha256"]
    assert first["run_dir"] == second["run_dir"]


def test_changing_token_policy_does_not_repeat_an_evaluated_corpus(tmp_path, monkeypatch):
    from training import backend, pipeline

    example(tmp_path, 1)
    example(tmp_path, 2)
    first = prepare(tmp_path, NOW)
    adapter = Path(first["run_dir"]) / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"test-only-adapter")
    atomic_json(
        Path(first["run_dir"]) / "evaluation.json",
        {
            "status": "candidate_evaluated",
            "dataset_sha256": first["dataset_sha256"],
            "optimizer_steps": 1,
            "adapter_sha256": backend.adapter_hash(adapter),
        },
    )
    policy = tmp_path / "changed.toml"
    original = pipeline.POLICY.read_text(encoding="utf-8")
    limit = tomllib.loads(original)["training"]["max_sequence_length"]
    policy.write_text(
        original.replace(f"max_sequence_length = {limit}", f"max_sequence_length = {limit // 2}"),
        encoding="utf-8",
    )
    monkeypatch.setattr(pipeline, "POLICY", policy)
    second = prepare(tmp_path, NOW)
    assert second["status"] == "already_trained_data"
    assert second["run_dir"] == first["run_dir"]


def test_incremental_preparation_skips_training_history_and_pins_parent(tmp_path):
    from training import backend
    from training.pipeline import latest_training_parent

    def complete(manifest, trained_at):
        run = Path(manifest["run_dir"])
        adapter = run / "adapter"
        adapter.mkdir()
        (adapter / "adapter_model.safetensors").write_bytes(manifest["dataset_sha256"].encode())
        model = manifest["policy"]["model"]
        evaluation = {
            "status": "candidate_evaluated",
            "dataset_sha256": manifest["dataset_sha256"],
            "base": model["base"],
            "revision": model["revision"],
            "trained_at": trained_at.isoformat(),
            "use_dora": True,
            "load_in_4bit": True,
            "optimizer_steps": 1,
            "adapter_sha256": backend.adapter_hash(adapter),
        }
        if "parent" in manifest:
            evaluation["parent"] = manifest["parent"]
        atomic_json(run / "evaluation.json", evaluation)
        return run

    example(tmp_path, 0)
    example(tmp_path, 1)
    first = prepare(tmp_path, NOW)
    first_run = complete(first, NOW)
    assert prepare(tmp_path, NOW)["status"] == "already_trained_data"

    _, _, target = example(tmp_path, 2)
    second = prepare(tmp_path, NOW)
    assert second["parent"]["run"] == first_run.name
    second_run = complete(second, NOW + timedelta(minutes=1))
    _, second_train, second_validation = verified_dataset(second_run)
    assert len(second_train) == 1
    assert [row["request_sha256"] for row in second_validation] == [target["request_sha256"]]

    _, late_source, late_target = example(tmp_path, 3)
    third = prepare(tmp_path, NOW)
    assert third["parent"]["run"] == second_run.name
    third_run = Path(third["run_dir"])
    _, third_train, third_validation = verified_dataset(third_run)
    assert [row["request_sha256"] for row in third_train] == [target["request_sha256"]]
    assert len(third_validation) == 1

    altered = deepcopy(third)
    altered["parent"]["run"] = first_run.name
    atomic_json(third_run / "manifest.json", altered)
    with pytest.raises(ValueError, match="학습 자료 또는 정책"):
        verified_dataset(third_run)
    atomic_json(third_run / "manifest.json", third)

    late_target["review_report"] = target["review_report"]
    atomic_json(
        tmp_path / "training" / "targets" / f"{late_source['record_id']}.json", late_target
    )
    scoped = prepare(
        tmp_path, NOW, parent_run=first_run, review_report=Path(target["review_report"])
    )
    assert scoped["parent"]["run"] == first_run.name
    assert scoped["parent"]["selection"] == "explicit"
    _, scoped_train, scoped_validation = verified_dataset(Path(scoped["run_dir"]))
    assert [row["request_sha256"] for row in scoped_train] == [target["request_sha256"]]
    assert [row["request_sha256"] for row in scoped_validation] == [late_target["request_sha256"]]

    (second_run / "adapter" / "adapter_model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="어댑터"):
        backend.train(third_run)

    experimental_run = complete(scoped, NOW + timedelta(minutes=2))
    atomic_json(experimental_run / "manifest.json", {**scoped, "experiment": "test_entry_format"})
    assert latest_training_parent(first_run.parent, first["policy"]["model"])["run"] == second_run.name


def test_day_plan_checks_use_request_time_and_do_not_rewrite_original():
    from training.day_plan import checked_request, checks

    request = {"messages": [
        {"role": "system", "content": "Plan."},
        {"role": "user", "content": json.dumps({"current_data": {"candidates": [{
            "symbol": "ABC",
            "current_price": "101",
            "intraday": {"trigger_at": (NOW - timedelta(minutes=6)).isoformat(), "opening_high": "100"},
        }]}})},
    ]}
    original = deepcopy(request)
    valid = checked_request(request, NOW)
    expired = checked_request(request, NOW + timedelta(milliseconds=1))
    assert request == original
    answer = {"proposals": [{
        "symbol": "ABC", "action": "buy", "fraction": 0.5, "reason": "101 101 101",
    }]}
    assert checks(answer, valid)["ineligible_buys"] == []
    result = checks(answer, expired)
    assert result["ineligible_buys"] == ["ABC"]
    assert result["repeated_number_reasons"] == ["ABC"]


def test_concise_plan_input_removes_old_evidence_without_changing_source():
    from training.day_plan import concise_request

    request = {
        "messages": [
            {"role": "system", "content": "Plan."},
            {"role": "user", "content": json.dumps({"current_data": {"candidates": [{
                "symbol": "ABC", "current_price": "99", "rank": 1,
                "evidence": "Confirmed breakout.",
                "intraday": {"trigger_at": NOW.isoformat(), "opening_high": "100"},
            }]}})},
        ],
        "format": Plan.model_json_schema(),
    }
    original = deepcopy(request)
    result = concise_request(request, NOW)
    data = json.loads(result["messages"][1]["content"])["current_data"]
    assert "evidence" not in data["candidates"][0]
    assert data["candidates"][0]["entry_signal_check"]["buy_eligible"] is False
    assert data["entry_evaluated_at"] == NOW.isoformat()
    assert result["format"]["$defs"]["Proposal"]["properties"]["reason"]["maxLength"] == 120
    assert request == original


def test_model_response_budget_and_symbols_remain_validated():
    proposals = [
        {"symbol": "ABC", "action": "buy", "fraction": 0.7, "reason": "조건"},
        {"symbol": "XYZ", "action": "buy", "fraction": 0.7, "reason": "조건"},
    ]
    with pytest.raises(ValueError, match="합계"):
        validate_answer("Plan", {"proposals": proposals}, ["ABC", "XYZ"])
    with pytest.raises(ValueError, match="원본 밖"):
        validate_answer("Plan", {"proposals": proposals[:1]}, ["XYZ"])


def test_parallel_pipeline_runs_do_not_share_the_same_lock(tmp_path):
    with exclusive(tmp_path):
        with pytest.raises(FileExistsError):
            with exclusive(tmp_path):
                pass
    with exclusive(tmp_path):
        pass


def backend_case(tmp_path, monkeypatch):
    from training import backend, pipeline, token_budget
    from us_trader.config import Settings

    monkeypatch.setattr(
        token_budget,
        "measure_rows",
        lambda rows, policy, data_dir: [
            dict(prompt=100, completion=100, total=200) for row in rows
        ],
    )
    example(tmp_path, 1)
    example(tmp_path, 2)
    manifest = prepare(tmp_path, NOW)
    folder = tmp_path / "training" / "runs" / manifest["dataset_sha256"][:20]
    adapter = folder / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"test-only-adapter")
    atomic_json(
        folder / "evaluation.json",
        {
            "adapter_sha256": backend.adapter_hash(adapter),
            "dataset_sha256": manifest["dataset_sha256"],
        },
    )
    atomic_json(
        folder / "ollama-model.json",
        {
            "model": "test-candidate",
            "dataset_sha256": manifest["dataset_sha256"],
        },
    )
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    monkeypatch.setattr(
        Settings,
        "load",
        classmethod(
            lambda cls: SimpleNamespace(model="test-baseline", ollama_url="http://127.0.0.1:11434")
        ),
    )
    return backend, manifest, folder


def test_native_comparison_checks_answers_without_broker_calls(tmp_path, monkeypatch):
    import httpx

    backend, _, folder = backend_case(tmp_path, monkeypatch)
    original_client = httpx.Client
    captured = []

    def answer(request):
        assert request.url.path == "/api/chat"
        body = json.loads(request.content)
        captured.append(body)
        response = {
            "proposals": [{"symbol": "ABC", "action": "hold", "fraction": 0.0, "reason": "검증"}]
        }
        if body["model"] == "test-candidate":
            response["proposals"][0].update(action="sell", fraction=1.0)
        return httpx.Response(200, json={"message": {"content": json.dumps(response)}})

    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kwargs: original_client(**kwargs, transport=httpx.MockTransport(answer)),
    )
    result = backend.compare(folder)
    assert [body["model"] for body in captured] == ["test-baseline", "test-candidate"]
    assert all(body["format"] == Plan.model_json_schema() for body in captured)
    assert result["responses"]["test-baseline"][0]["validation_error"] is None
    assert "보유하지 않은" in result["responses"]["test-candidate"][0]["validation_error"]
    assert result["active_model_changed"] is False
    assert not (tmp_path / ".env").exists()


def test_activation_requires_comparison_proof_then_changes_only_model(tmp_path, monkeypatch):
    backend, manifest, folder = backend_case(tmp_path, monkeypatch)
    env = tmp_path / ".env"
    env.write_text("OLLAMA_MODEL=test-baseline\nUNRELATED_SETTING=keep\n", encoding="utf-8")
    comparison = {
        "baseline_model": "test-baseline",
        "candidate_model": "test-candidate",
        "dataset_sha256": manifest["dataset_sha256"],
        "compared_at": NOW.isoformat(),
        "responses": {"test-candidate": [{"validation_error": None}]},
    }
    atomic_json(folder / "comparison.json", comparison)
    reports = {}
    for role in ["day_trader", "ai_berkshire", "tradingagents"]:
        path = tmp_path / f"{role}.md"
        path.write_text("임시 모델 비교 보고", encoding="utf-8")
        reports[role] = str(path.resolve())
    decision = {
        "promote": True,
        "comparison_sha256": "incorrect",
        "reviewed_at": NOW.isoformat(),
        "review_reports": reports,
        "reason": "테스트용 채택 근거",
    }
    atomic_json(folder / "promotion.json", decision)
    with pytest.raises(ValueError, match="메인의 채택 판정"):
        backend.activate(folder)
    assert "OLLAMA_MODEL=test-baseline" in env.read_text(encoding="utf-8")
    decision["comparison_sha256"] = digest(comparison)
    atomic_json(folder / "promotion.json", decision)
    calls = []
    monkeypatch.setattr(backend.subprocess, "run", lambda *args, **kwargs: calls.append(args[0]))
    result = backend.activate(folder)
    assert calls == [["ollama", "show", "test-candidate"]]
    assert result["status"] == "selected_for_next_start"
    assert result["previous_model"] == "test-baseline"
    assert result["running_process_restarted"] is False
    assert (
        env.read_text(encoding="utf-8") == "OLLAMA_MODEL=test-candidate\nUNRELATED_SETTING=keep\n"
    )

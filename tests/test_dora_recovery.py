from __future__ import annotations

import json

import pytest

from training.recovery import Recovery


def test_evaluation_keeps_completed_cases_after_interruption(tmp_path):
    identity = {"dataset_sha256": "dataset", "revision": "fixed"}
    first = Recovery(tmp_path, identity)
    calls = []

    def interrupted(index):
        calls.append(index)
        if index == 1:
            raise RuntimeError("power interruption")
        return {"response": str(index), "validation_error": None}

    with pytest.raises(RuntimeError, match="interruption"):
        first.collect("generated_cases", 3, interrupted)
    second = Recovery(tmp_path, identity)
    result = second.collect("generated_cases", 3, lambda i: calls.append(i) or {"response": str(i)})
    assert calls == [0, 1, 1, 2]
    assert [r["response"] for r in result] == ["0", "1", "2"]


def test_recovery_rejects_wrong_dataset_and_changed_adapter(tmp_path):
    state = Recovery(tmp_path, {"dataset_sha256": "first"})
    state.update(adapter_sha256="original")
    with pytest.raises(ValueError, match="identity"):
        Recovery(tmp_path, {"dataset_sha256": "second"})
    with pytest.raises(ValueError, match="adapter"):
        state.bind_adapter("changed")
    assert json.loads((tmp_path / "recovery.json").read_text())["adapter_sha256"] == "original"


def test_uncommitted_checkpoint_is_ignored_and_committed_state_is_verified(tmp_path):
    state = Recovery(tmp_path, {"dataset_sha256": "first"})
    pending = tmp_path / "checkpoints" / "unfinished.tmp"
    pending.mkdir(parents=True)
    (pending / "state.bin").write_bytes(b"partial")
    assert state.checkpoint() is None
    state.save_checkpoint(1, lambda p: p.write_bytes(b"complete"))
    checkpoint = state.checkpoint()
    assert checkpoint.read_bytes() == b"complete"
    checkpoint.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checkpoint"):
        state.checkpoint()


def test_dead_pid_lock_can_be_recovered_but_a_live_owner_is_preserved(tmp_path, monkeypatch):
    from training import pipeline

    path = tmp_path / "pipeline.lock"
    path.write_text("12345")
    monkeypatch.setattr(pipeline, "process_running", lambda pid: False)
    with pipeline.exclusive(tmp_path):
        assert path.read_text() != "12345"
        with pytest.raises(FileExistsError):
            with pipeline.exclusive(tmp_path):
                pytest.fail("duplicate pipeline")
    path.write_text("12345")
    monkeypatch.setattr(pipeline, "process_running", lambda pid: True)
    with pytest.raises(FileExistsError):
        with pipeline.exclusive(tmp_path):
            pytest.fail("live worker stolen")
    assert path.read_text() == "12345"


def test_viewer_accepts_evaluation_resume_for_exact_same_run(tmp_path):
    from training.watch import matches_run

    run = tmp_path / "data/training/runs/abc"
    prepared = "2026-10-31T14:25:00+00:00"
    resumed = "2026-11-01T01:31:00+00:00"
    command = "python -m training.pipeline evaluate --run-dir data/training/runs/abc"
    assert matches_run(command, run, prepared, resumed)
    assert not matches_run(command + "-other", run, prepared, resumed)


def test_resume_selects_evaluation_without_starting_new_training(tmp_path, monkeypatch):
    from test_dora_pipeline import backend_case

    from us_trader.decision_memory import atomic_json

    backend, manifest, run = backend_case(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="복구 기록"):
        backend.resume(run)
    atomic_json(run / "model-revision.json", {"revision": "fixed"})
    state = Recovery(
        run,
        {
            "dataset_sha256": manifest["dataset_sha256"],
            "base": manifest["policy"]["model"]["base"],
            "revision": "fixed",
        },
    )
    state.update(training_complete=True)
    calls = []
    monkeypatch.setattr(backend, "train", lambda folder, **kw: calls.append((folder, kw)) or {})
    backend.resume(run)
    assert calls == [(run, {"evaluation_only": True})]

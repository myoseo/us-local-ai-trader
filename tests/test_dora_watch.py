from pathlib import Path

from training.watch import inspect, matches_run, profile_progress, render


def sample(count):
    return [
        {
            "thread_name": "MainThread",
            "frames": [
                {
                    "name": "nll",
                    "filename": r"C:\project\training\backend.py",
                    "line": 145,
                    "locals": [
                        {"name": "count", "repr": str(count)},
                        {"name": "secret", "repr": "must-not-be-displayed"},
                    ],
                }
            ],
        }
    ]


def test_baseline_cases_are_separate_from_optimizer_steps():
    result = profile_progress(
        sample(605),
        0,
        [
            {"completion_tokens": 199},
            {"completion_tokens": 203},
            {"completion_tokens": 203},
        ],
    )
    assert result == {"phase": "baseline_evaluation", "evaluation_cases_completed": 3}
    assert "must-not-be-displayed" not in str(result)


def test_post_training_evaluation_is_identified():
    assert profile_progress(sample(199), 21, [{"completion_tokens": 199}]) == {
        "phase": "candidate_evaluation",
        "evaluation_cases_completed": 1,
    }


def test_unknown_profile_count_is_not_rounded_to_completed_case():
    assert profile_progress(sample(198), 0, [{"completion_tokens": 199}]) == {
        "phase": "baseline_evaluation",
        "evaluation_cases_completed": None,
    }


def test_reused_pid_and_other_run_are_rejected():
    run = Path("C:/project/data/training/runs/abc")
    command = "python.exe -m training.pipeline train --run-dir data/training/runs/abc"
    prepared = "2026-10-31T14:25:00+00:00"
    assert matches_run(command, run, prepared, "2026-10-31T14:26:00+00:00")
    assert not matches_run(command, run, prepared, "2026-10-31T14:24:00+00:00")
    assert not matches_run(
        command.replace("/abc", "/xyz"), run, prepared, "2026-10-31T14:26:00+00:00"
    )
    assert not matches_run(
        command.replace("/abc", "/abc-other"), run, prepared, "2026-10-31T14:26:00+00:00"
    )


def test_no_run_is_idle_and_read_only(tmp_path):
    assert inspect(tmp_path)["phase"] == "idle"
    assert list(tmp_path.iterdir()) == []


def test_run_outside_training_folder_is_rejected(tmp_path):
    import json

    import pytest

    folder = tmp_path / "training"
    folder.mkdir()
    (folder / "latest.json").write_text(json.dumps({"run_dir": str(tmp_path.parent)}))
    with pytest.raises(ValueError, match="학습 자료 폴더"):
        inspect(tmp_path)


def test_unknown_case_count_remains_unknown_in_display():
    status = {
        "observed_at": "2026-11-01T01:30:00+09:00",
        "phase": "baseline_evaluation",
        "evaluation_cases_completed": None,
        "evaluation_cases": 21,
        "completed_steps": 0,
        "total_steps": 21,
        "selected_model": "qwen3:8b",
        "model_selection_record": False,
        "run": "abc",
        "log_path": "train.log",
    }
    screen = render(status)
    assert "기준 평가: 세부 건수 미확인" in screen
    assert "가중치 학습: 0/21단계 완료" in screen

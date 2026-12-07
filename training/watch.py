"""Console viewer for an existing DoRA run. This module never starts training."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from us_trader.config import Settings

ROOT = Path(__file__).resolve().parent.parent
KST = ZoneInfo("Asia/Seoul")
PHASES = {
    "baseline_evaluation": "학습 전 기준 평가",
    "training": "가중치 학습",
    "candidate_evaluation": "학습 후 평가",
    "generation": "응답 생성·검사",
    "complete": "학습·평가 완료",
    "unknown": "실행 중 · 상세 단계 확인 중",
    "stopped": "작업 종료 · 완료 결과 없음",
    "unverified": "작업 식별 확인 중",
    "idle": "학습 실행 기록 없음",
}


def read_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def capture(command: list[str], timeout: int = 8) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8-sig",
        errors="replace",
        timeout=timeout,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )


def matches_run(command: str, run: Path, prepared_at: str, created_at: str) -> bool:
    normalized = command.replace("\\", "/").lower()
    if not re.search(r"\btraining\.pipeline\s+(?:train|evaluate)\b", normalized):
        return False
    relative = f"data/training/runs/{run.name}".lower()
    paths = [str(run).replace("\\", "/").lower(), relative]
    if "--run-dir" not in normalized or not any(
        re.search(re.escape(path) + r"(?=$|[\s\"'])", normalized) for path in paths
    ):
        return False
    try:
        prepared = datetime.fromisoformat(prepared_at)
        created = datetime.fromisoformat(created_at)
        return bool(prepared.tzinfo and created.tzinfo and created >= prepared)
    except (TypeError, ValueError):
        return False


def process_status(pid: int, run: Path, manifest: dict) -> str:
    if os.name != "nt":
        return "unverified"
    command = (
        "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false); "
        f"Get-CimInstance Win32_Process -Filter 'ProcessId = {pid}' | "
        "Select-Object @{Name='CreationDate';"
        "Expression={$_.CreationDate.ToUniversalTime().ToString('o')}},CommandLine | "
        "ConvertTo-Json -Compress"
    )
    try:
        result = capture(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command])
        if result.returncode:
            return "unverified"
        if not result.stdout.strip():
            return "stopped"
        info = json.loads(result.stdout)
        return (
            "running"
            if matches_run(info["CommandLine"], run, manifest["prepared_at"], info["CreationDate"])
            else "unverified"
        )
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired):
        return "unverified"


def profile_progress(threads: list[dict], completed_steps: int, lengths: list[dict]) -> dict:
    main = next((x for x in threads if x.get("thread_name") == "MainThread"), {})
    frames = main.get("frames", [])
    nll = next(
        (
            x
            for x in frames
            if x.get("name") == "nll"
            and x.get("filename", "").replace("\\", "/").endswith("training/backend.py")
        ),
        None,
    )
    if nll is None:
        names = {x.get("name") for x in frames}
        phase = (
            "generation"
            if "generate" in names
            else "training"
            if names & {"backward", "_engine_run_backward", "step"}
            else "unknown"
        )
        return {"phase": phase, "evaluation_cases_completed": None}
    raw = nll.get("locals") or []
    values = {x.get("name"): x.get("repr", "") for x in raw} if isinstance(raw, list) else {}
    completed = None
    if values.get("count", "").isdigit():
        observed = int(values["count"])
        cumulative = 0
        completed = 0 if observed == 0 else None
        for index, row in enumerate(lengths, 1):
            cumulative += row["completion_tokens"]
            if cumulative == observed:
                completed = index
                break
    return {
        "phase": "baseline_evaluation" if completed_steps == 0 else "candidate_evaluation",
        "evaluation_cases_completed": completed,
    }


def inspect(data_dir: Path) -> dict:
    folder = data_dir.resolve() / "training"
    latest = read_object(folder / "latest.json")
    if not latest.get("run_dir"):
        return {"phase": "idle", "observed_at": datetime.now(KST).isoformat()}
    run = Path(latest["run_dir"]).resolve()
    if not run.is_relative_to(folder / "runs"):
        raise ValueError("학습 자료 폴더 안의 실행만 표시할 수 있습니다.")
    manifest = read_object(run / "manifest.json")
    config = manifest.get("policy", {}).get("training", {})
    total = min(
        math.ceil(
            manifest.get("train_examples", 0) / max(config.get("gradient_accumulation", 1), 1)
        ),
        config.get("max_steps", 0),
    )
    log = run / "train.log"
    try:
        content = log.read_text(encoding="utf-8", errors="replace")
        log_at = datetime.fromtimestamp(log.stat().st_mtime, UTC).astimezone(KST).isoformat()
    except OSError:
        content, log_at = "", None
    steps = [int(x) for x in re.findall(r"^DoRA optimizer step (\d+)", content, re.M)]
    result = {
        "observed_at": datetime.now(KST).isoformat(),
        "run": run.name,
        "phase": "unverified",
        "process": "unverified",
        "completed_steps": max(steps, default=0),
        "total_steps": total,
        "evaluation_cases_completed": None,
        "evaluation_cases": manifest.get("validation_examples", 0),
        "generation_errors": None,
        "model_selection_record": (run / "activation.json").is_file(),
        "log_updated_at": log_at,
        "log_path": str(log),
        "selected_model": Settings.load().model,
        "detail_available": False,
    }
    evaluation = read_object(run / "evaluation.json")
    if evaluation and evaluation.get("dataset_sha256") == manifest.get("dataset_sha256"):
        result.update(
            phase="complete",
            completed_steps=evaluation.get("optimizer_steps", result["completed_steps"]),
            generation_errors=sum(
                bool(x.get("validation_error")) for x in evaluation.get("generated_cases", [])
            ),
        )
        return result
    try:
        pid = int((folder / "pipeline.lock").read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        result["phase"] = "stopped"
        result["process"] = "stopped"
        return result
    result["pid"] = pid
    state = process_status(pid, run, manifest)
    result.update(process=state, phase="unknown" if state == "running" else state)
    recovery = read_object(run / "recovery.json")
    if state == "running" and recovery.get("identity", {}).get("dataset_sha256") == manifest.get(
        "dataset_sha256"
    ):
        result["completed_steps"] = max(
            result["completed_steps"], recovery.get("optimizer_steps", 0)
        )
        collection = recovery.get("active_collection")
        if (
            collection is None
            and recovery.get("training_complete")
            and recovery.get("candidate_completion_nll") is not None
        ):
            collection = "generated_cases"
            recovery.setdefault(
                "collection_total",
                min(
                    manifest.get("validation_examples", 0),
                    manifest.get("policy", {}).get("evaluation", {}).get("max_generation_cases", 0),
                ),
            )
        phases = {
            "baseline_cases": "baseline_evaluation",
            "candidate_cases": "candidate_evaluation",
            "generated_cases": "generation",
        }
        if collection in phases:
            result.update(phase=phases[collection], detail_available=True)
            if collection == "generated_cases":
                result["generation_cases_completed"] = len(recovery.get(collection, []))
                result["generation_cases"] = recovery["collection_total"]
            else:
                result["evaluation_cases_completed"] = len(recovery.get(collection, []))
            return result
    executable = shutil.which("py-spy") or str(ROOT / ".scratch/dora-training/debug/py-spy.exe")
    if state == "running" and Path(executable).is_file():
        try:
            sample = capture(
                [
                    executable,
                    "dump",
                    "--pid",
                    str(pid),
                    "--full-filenames",
                    "--nonblocking",
                    "--json",
                    "--locals",
                ]
            )
            if sample.returncode == 0:
                # Only scalar progress is used; captured inputs and locals are never displayed/saved.
                rows = read_object(run / "preflight.json").get("lengths", [])
                validation = [x for x in rows if x.get("split") == "validation"]
                result.update(
                    profile_progress(
                        json.loads(sample.stdout), result["completed_steps"], validation
                    )
                )
                result["detail_available"] = True
        except (OSError, ValueError, KeyError, subprocess.TimeoutExpired):
            pass
    return result


def render(status: dict) -> str:
    phase = status["phase"]
    lines = [
        "DoRA 학습 실시간 보기",
        "=" * 62,
        f"화면 갱신: {status['observed_at'][:19].replace('T', ' ')} (한국시간)",
        f"현재 단계: {PHASES.get(phase, '상세 단계 확인 중')}",
    ]
    if phase != "idle":
        completed = status.get("evaluation_cases_completed")
        if phase in {"baseline_evaluation", "candidate_evaluation"}:
            label = "기준 평가" if phase == "baseline_evaluation" else "학습 후 평가"
            value = (
                "세부 건수 미확인"
                if completed is None
                else f"{completed}/{status['evaluation_cases']}건 완료"
            )
            lines.append(f"{label}: {value}")
        lines += [
            f"가중치 학습: {status['completed_steps']}/{status['total_steps']}단계 완료",
            f"선택 모델: {status['selected_model']}",
            f"모델 선택 변경 기록: {'있음 · 다음 시작에 적용' if status['model_selection_record'] else '없음'}",
        ]
        if status.get("generation_errors") is not None:
            lines.append(f"응답 검사 오류: {status['generation_errors']}건")
        if status.get("generation_cases_completed") is not None:
            lines.append(
                f"응답 생성 검사: {status['generation_cases_completed']}/{status['generation_cases']}건 완료"
            )
        if status.get("log_updated_at"):
            lines.append(f"마지막 학습 로그: {status['log_updated_at'][:19].replace('T', ' ')}")
        lines += [f"실행: {status['run']}", f"학습 로그: {status['log_path']}"]
    lines += [
        "",
        "약 5초마다 새로 확인합니다. 세부 정보가 없으면 진행률을 추정하지 않습니다.",
        "이 창은 조회용입니다. 창을 닫거나 Ctrl+C를 눌러도 학습은 계속됩니다.",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="실행 중인 DoRA 학습을 읽기 전용으로 표시합니다.")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    data_dir = args.data_dir or Settings.load().data_dir
    try:
        while True:
            try:
                status = inspect(data_dir)
                screen = (
                    json.dumps(status, ensure_ascii=False, indent=2)
                    if args.json
                    else render(status)
                )
            except (OSError, ValueError, KeyError) as exc:
                screen = f"상태를 읽는 중입니다: {type(exc).__name__}"
            if not args.once and not args.json:
                os.system("cls" if os.name == "nt" else "clear")
            print(screen, flush=True)
            if args.once:
                return 0
            time.sleep(5)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())

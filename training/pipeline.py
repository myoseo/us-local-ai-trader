from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tomllib
from contextlib import contextmanager
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from us_trader.config import Settings
from us_trader.decision_memory import DecisionMemory, atomic_json, read_json
from us_trader.domain import Plan
from us_trader.ollama import Ranking

ROOT = Path(__file__).resolve().parent.parent
POLICY = ROOT / "training" / "policy.toml"


def digest(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def request_digest(trace: dict[str, Any]) -> str:
    return digest({"stage": trace["stage"], "request": trace["request"]})


def aware(value: str) -> datetime:
    result = datetime.fromisoformat(value)
    if result.tzinfo is None:
        raise ValueError("시간대가 필요합니다.")
    return result


def validate_answer(
    stage: str, answer: Any, symbols: list[str], current_data: Any = None
) -> dict[str, Any]:
    model = Ranking if stage == "Ranking" else Plan if stage == "Plan" else None
    if model is None:
        raise ValueError("지원하는 단계는 Ranking/Plan입니다.")
    parsed = model.model_validate(answer).model_dump(mode="json")
    items = parsed["scores"] if stage == "Ranking" else parsed["proposals"]
    returned = [item["symbol"] for item in items]
    if len(returned) != len(set(returned)) or not set(returned) <= set(symbols):
        raise ValueError("응답의 종목이 중복되거나 원본 밖에 있습니다.")
    if stage == "Ranking" and set(returned) != set(symbols):
        raise ValueError("순위 응답에 모든 종목이 필요합니다.")
    if stage == "Plan":
        total = sum(
            (Decimal(str(x["fraction"])) for x in items if x["action"] == "buy"), Decimal(0)
        )
        if total > 1:
            raise ValueError("매수 비중 합계가 1을 넘습니다.")
        if current_data is not None:
            for item in items:
                if item["fraction"] <= 0:
                    continue
                if item["action"] == "buy" and Decimal(str(current_data["cash_usd"])) <= 0:
                    raise ValueError("가용 현금이 없는 매수 정답입니다.")
                positions = current_data.get("positions", {})
                if item["action"] == "sell" and (
                    item["symbol"] not in positions
                    or Decimal(str(positions[item["symbol"]]["quantity"])) <= 0
                ):
                    raise ValueError("보유하지 않은 종목의 매도 정답입니다.")
    return parsed


def checked_target(target: dict[str, Any], memory: DecisionMemory, now: datetime) -> dict[str, Any]:
    required = {
        "schema_version",
        "record_id",
        "request_index",
        "request_sha256",
        "corrected_response",
        "reviewed_at",
        "decision_time_only",
        "original_input_only",
        "review_report",
    }
    if set(target) != required or target["schema_version"] != 1:
        raise ValueError("학습 정답의 필드 또는 버전이 다릅니다.")
    if target["decision_time_only"] is not True:
        raise ValueError("판단 당시 자료만 사용한 정답이어야 합니다.")
    if target["original_input_only"] is not True:
        raise ValueError("실제 입력 밖의 사실을 학습 정답에 넣을 수 없습니다.")
    if not re.fullmatch(r"[A-Z0-9.\-]{1,20}-[a-f0-9]{32}", target["record_id"]):
        raise ValueError("원본 식별값이 잘못됐습니다.")
    source = memory.source(target["record_id"])
    if source["record_id"] != f"{source['symbol']}-{source['analysis_id']}":
        raise ValueError("원본과 분석 회차 식별값이 다릅니다.")
    if source["mode"] not in {"paper", "live"} or source["analysis_status"] != "ok":
        raise ValueError("실제 시세의 정상 완료 기록만 학습에 사용합니다.")
    reviewed = aware(target["reviewed_at"])
    if not aware(source["finished_at"]) <= reviewed <= now:
        raise ValueError("학습 정답의 검토 시각이 잘못됐습니다.")
    report = Path(target["review_report"])
    if not report.is_absolute() or not report.is_file():
        raise ValueError("실제 검토 보고서의 절대 경로가 필요합니다.")
    index = target["request_index"]
    if type(index) is not int or index < 0:
        raise ValueError("요청 인덱스가 잘못됐습니다.")
    trace = source["requests"][index]
    if target["request_sha256"] != request_digest(trace):
        raise ValueError("당시 요청의 해시가 다릅니다.")
    symbols = trace["symbols"]
    if not symbols or len(symbols) != len(set(symbols)):
        raise ValueError("원본 요청 종목이 잘못됐습니다.")
    provenance = []
    for symbol in symbols:
        peer_id = f"{symbol}-{source['analysis_id']}"
        peer = memory.source(peer_id)
        feedback, _ = memory.validate_feedback(memory.feedback_dir / f"{peer_id}.json", now)
        if peer["analysis_status"] != "ok" or peer["mode"] != source["mode"]:
            raise ValueError("한 요청에 포함된 모든 종목의 정상 원본이 필요합니다.")
        if peer["trading_style"] != source["trading_style"]:
            raise ValueError("요청 안의 매매 방식이 다릅니다.")
        if not feedback.enabled or feedback.verdict == "insufficient_data":
            raise ValueError("한 요청의 모든 종목에 활성 검토가 필요합니다.")
        if feedback.reviewed_at > reviewed:
            raise ValueError("학습 정답은 연결된 피드백 검토 이후에 작성해야 합니다.")
        if not any(request_digest(t) == target["request_sha256"] for t in peer["requests"]):
            raise ValueError("종목별 원본이 같은 요청을 참조하지 않습니다.")
        provenance.append(
            {
                "record_id": peer_id,
                "source_sha256": digest(peer),
                "feedback_sha256": digest(feedback.model_dump(mode="json")),
            }
        )
    current_data = json.loads(trace["request"]["messages"][1]["content"])["current_data"]
    answer = validate_answer(trace["stage"], target["corrected_response"], symbols, current_data)
    messages = trace["request"]["messages"]
    if [m.get("role") for m in messages] != ["system", "user"]:
        raise ValueError("당시 system/user 요청이 필요합니다.")
    if any(not isinstance(m.get("content"), str) for m in messages):
        raise ValueError("메시지 내용은 문자열이어야 합니다.")
    prompt = [dict(m) for m in messages]
    prompt[0]["content"] += "\nRequired JSON schema: " + json.dumps(
        trace["request"]["format"], ensure_ascii=False, separators=(",", ":")
    )
    return {
        "request_sha256": target["request_sha256"],
        "source_record_id": source["record_id"],
        "analysis_id": source["analysis_id"],
        "recorded_at": source["recorded_at"],
        "trading_style": source["trading_style"],
        "stage": trace["stage"],
        "symbols": symbols,
        "prompt": prompt,
        "completion": json.dumps(answer, ensure_ascii=False, separators=(",", ":")),
        "original_request": trace["request"],
        "review_report": str(report),
        "review_sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
        "provenance": provenance,
    }


def split_examples(examples: list[dict[str, Any]], fraction: float):
    if not 0 < fraction < 1:
        raise ValueError("평가 비율은 0과 1 사이여야 합니다.")
    # One analysis may contain multiple batches and styles; keep the whole time together.
    groups: dict[datetime, list[dict[str, Any]]] = {}
    analysis_times: dict[str, datetime] = {}
    seen: dict[str, str] = {}
    for example in sorted(examples, key=lambda x: aware(x["recorded_at"])):
        timestamp = aware(example["recorded_at"])
        previous = analysis_times.setdefault(example["analysis_id"], timestamp)
        if previous != timestamp:
            raise ValueError("같은 분석 회차의 시작 시각이 다릅니다.")
        key = digest(example["prompt"])
        completion = example["completion"]
        if key in seen:
            if seen[key] != completion:
                raise ValueError("같은 입력에 서로 다른 정답이 있습니다. 검토를 다시 확인하세요.")
            continue
        seen[key] = completion
        groups.setdefault(aware(example["recorded_at"]), []).append(example)
    ordered = sorted(groups)
    if len(ordered) < 2:
        return [], []
    count = min(len(ordered) - 1, max(1, round(len(ordered) * fraction)))
    cutoff = ordered[-count]
    train = [row for key in ordered if key < cutoff for row in groups[key]]
    validation = [row for key in ordered if key >= cutoff for row in groups[key]]
    return train, validation


def write_lines(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )


def read_lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def dataset_digest(train: list, validation: list, policy: dict, parent: dict | None = None) -> str:
    learning_policy = {key: policy[key] for key in ["model", "training", "evaluation"]}
    contents = {"train": train, "validation": validation, "policy": learning_policy}
    if parent is not None:
        contents["parent"] = parent
    return digest(contents)


def read_dataset(run_dir: Path):
    manifest = read_json(run_dir / "manifest.json")
    train = read_lines(run_dir / "train.jsonl")
    validation = read_lines(run_dir / "validation.jsonl")
    if (
        dataset_digest(train, validation, manifest["policy"], manifest.get("parent"))
        != manifest["dataset_sha256"]
    ):
        raise ValueError("준비 후 학습 자료 또는 정책이 변경되었습니다.")
    return manifest, train, validation


def verified_dataset(run_dir: Path):
    manifest, train, validation = read_dataset(run_dir)
    memory = DecisionMemory(run_dir.parent.parent.parent)
    for row in train + validation:
        if (
            hashlib.sha256(Path(row["review_report"]).read_bytes()).hexdigest()
            != row["review_sha256"]
        ):
            raise ValueError("준비 후 검토 보고서가 변경되었습니다.")
        for item in row["provenance"]:
            feedback, source = memory.validate_feedback(
                memory.feedback_dir / f"{item['record_id']}.json", datetime.now(UTC)
            )
            if (
                digest(source) != item["source_sha256"]
                or digest(feedback.model_dump(mode="json")) != item["feedback_sha256"]
            ):
                raise ValueError("준비 후 원본 또는 피드백이 변경되었습니다.")
    return manifest, train, validation


def parent_reference(name: str, result: dict) -> dict:
    return {
        "run": name,
        "dataset_sha256": result["dataset_sha256"],
        "adapter_sha256": result["adapter_sha256"],
        "revision": result["revision"],
    }


def latest_training_parent(runs: Path, model: dict) -> dict | None:
    candidates = []
    for path in runs.glob("*/evaluation.json"):
        result = read_json(path)
        if (
            result.get("status") == "candidate_evaluated"
            and result.get("trained_at")
            and result.get("base") == model["base"]
            and (not model.get("revision") or result.get("revision") == model["revision"])
        ):
            if read_json(path.parent / "manifest.json").get("experiment"):
                continue
            candidates.append((aware(result["trained_at"]), path.parent.name, result))
    if not candidates:
        return None
    _, name, result = max(candidates, key=lambda item: item[:2])
    return parent_reference(name, result)


def verified_parent(runs: Path, parent: dict, policy: dict):
    from training.backend import adapter_hash

    run = (runs / parent["run"]).resolve()
    if run.parent != runs.resolve() or run.name != parent["run"]:
        raise ValueError("이전 학습 실행 경로를 확인할 수 없습니다.")
    manifest, train, _ = read_dataset(run)
    evaluation = read_json(run / "evaluation.json")
    config = manifest["policy"]["training"]
    current = policy["training"]
    if (
        evaluation.get("status") != "candidate_evaluated"
        or evaluation.get("dataset_sha256") != parent["dataset_sha256"]
        or manifest["dataset_sha256"] != parent["dataset_sha256"]
        or evaluation.get("adapter_sha256") != parent["adapter_sha256"]
        or adapter_hash(run / "adapter") != parent["adapter_sha256"]
        or evaluation.get("base") != policy["model"]["base"]
        or evaluation.get("revision") != parent["revision"]
        or policy["model"].get("revision", parent["revision"]) != parent["revision"]
        or evaluation.get("parent") != manifest.get("parent")
        or not evaluation.get("use_dora")
        or not evaluation.get("load_in_4bit")
        or any(config[key] != current[key] for key in ("rank", "alpha"))
        or set(config["target_modules"]) != set(current["target_modules"])
        or not train
        or evaluation.get("optimizer_steps", 0) * config["gradient_accumulation"] < len(train)
    ):
        raise ValueError("이전 학습 자료 또는 DoRA 어댑터의 이어 학습 근거를 확인할 수 없습니다.")
    return run, manifest, train


def training_history(runs: Path, parent: dict, policy: dict) -> dict[str, set[str]]:
    history: dict[str, set[str]] = {}
    visited = set()
    while parent is not None:
        if parent["run"] in visited:
            raise ValueError("이전 학습 실행 연결이 순환합니다.")
        visited.add(parent["run"])
        _, manifest, train = verified_parent(runs, parent, policy)
        for row in train:
            history.setdefault(digest(row["prompt"]), set()).add(row["completion"])
        parent = manifest.get("parent")
    return history


def prepare(
    data_dir: Path,
    now: datetime,
    *,
    parent_run: Path | None = None,
    review_report: Path | None = None,
) -> dict[str, Any]:
    policy = tomllib.loads(POLICY.read_text(encoding="utf-8"))
    folder = data_dir / "training"
    runs = folder / "runs"
    if parent_run is None:
        parent = latest_training_parent(runs, policy["model"])
    else:
        parent_run = parent_run.resolve()
        if parent_run.parent != runs.resolve():
            raise ValueError("이 프로젝트의 완료된 시작 어댑터 실행을 지정하세요.")
        parent = parent_reference(parent_run.name, read_json(parent_run / "evaluation.json"))
        parent["selection"] = "explicit"
    if review_report is not None:
        review_report = review_report.resolve(strict=True)
    memory = DecisionMemory(data_dir)
    examples, rejected = [], []
    for path in sorted((folder / "targets").glob("*.json")):
        try:
            target = read_json(path)
            if review_report is not None and Path(target["review_report"]).resolve() != review_report:
                continue
            examples.append(checked_target(target, memory, now))
        except (ValueError, OSError, KeyError, IndexError, TypeError) as exc:
            rejected.append({"file": path.name, "reason": str(exc)})
    token_summary = None
    if policy["training"].get("measure_token_budget") and examples:
        from training.token_budget import measure_rows

        originals = examples
        counts = measure_rows(originals, policy, data_dir)
        examples = []
        limit = policy["training"]["max_sequence_length"]
        response_limit = policy["training"].get(
            "long_response_max_new_tokens", policy["training"]["max_new_tokens"]
        )
        eligible = []
        response_excluded = 0
        for row, size in zip(originals, counts, strict=True):
            if size["total"] != size["prompt"] + size["completion"] or min(size.values()) < 0:
                raise ValueError("토큰 측정 결과가 올바르지 않습니다.")
            if size["total"] > limit:
                rejected.append(
                    {
                        "request_sha256": row["request_sha256"],
                        "tokens": size["total"],
                        "reason": f"입력·정답 {limit}토큰 초과: 원본·정답을 자르지 않고 보류",
                    }
                )
                continue
            if size["completion"] > response_limit:
                response_excluded += 1
                rejected.append(
                    {
                        "request_sha256": row["request_sha256"],
                        "tokens": size["completion"],
                        "reason": f"정답 {response_limit}토큰 생성 한도 초과: 정답을 자르지 않고 보류",
                    }
                )
                continue
            examples.append(row)
            eligible.append(size["total"])
        token_summary = {
            "limit": limit,
            "retained": len(examples),
            "excluded_over_limit": len(originals) - len(examples),
            "excluded_response_limit": response_excluded,
            "max_original": max(x["total"] for x in counts),
            "max_retained": max(eligible, default=0),
            "total_original_tokens": sum(x["total"] for x in counts),
            "total_retained_tokens": sum(eligible),
            "measurements": [
                dict(request_sha256=row["request_sha256"], **size)
                for row, size in zip(originals, counts, strict=True)
            ],
        }
        atomic_json(folder / "token-budget.json", token_summary)
    train, validation = split_examples(examples, policy["evaluation"]["holdout_fraction"])
    if parent and (train or parent_run is not None):
        history = training_history(runs, parent, policy)
        train = [
            row for row in train
            if row["completion"] not in history.get(digest(row["prompt"]), ())
        ]
        validation = [row for row in validation if digest(row["prompt"]) not in history]
        if not train and validation:
            previous = read_json(runs / parent["run"] / "manifest.json")
            result = dict(
                previous,
                status="already_trained_data",
                reason="이 어댑터에서 학습할 새 정답이 아직 없습니다.",
                requested_policy=policy,
                token_summary=token_summary,
                current_selection={
                    "train_examples": 0,
                    "validation_examples": len(validation),
                    "accepted_targets": len(examples),
                    "rejected_targets": rejected,
                },
            )
            atomic_json(folder / "latest.json", result)
            return result
    config = policy["training"]
    train = train[: config["max_steps"] * config["gradient_accumulation"]]
    validation_limit = policy["evaluation"].get("max_validation_examples", len(validation))
    validation = validation[-validation_limit:] if validation_limit else []
    content_hash = dataset_digest(train, validation, policy, parent)
    run_dir = folder / "runs" / content_hash[:20]
    manifest_path = run_dir / "manifest.json"
    if not parent and not manifest_path.exists():

        def content_key(row):
            return digest({key: row[key] for key in ("request_sha256", "prompt", "completion")})

        corpus = {content_key(row) for row in train + validation}
        for previous_path in sorted((folder / "runs").glob("*/evaluation.json")):
            previous_dir = previous_path.parent
            previous_manifest = read_json(previous_dir / "manifest.json")
            evaluation = read_json(previous_path)
            if evaluation.get("dataset_sha256") != previous_manifest["dataset_sha256"]:
                continue
            previous_rows = {
                "train": read_lines(previous_dir / "train.jsonl"),
                "validation": read_lines(previous_dir / "validation.jsonl"),
            }
            previous_corpus = {
                content_key(row) for row in previous_rows["train"] + previous_rows["validation"]
            }
            previous_revision = previous_manifest["policy"]["model"].get("revision")
            if (previous_dir / "model-revision.json").is_file():
                previous_revision = read_json(previous_dir / "model-revision.json")["revision"]
            same_model = previous_manifest["policy"]["model"]["base"] == policy["model"][
                "base"
            ] and (
                not policy["model"].get("revision")
                or previous_revision == policy["model"]["revision"]
            )
            if corpus and same_model and corpus <= previous_corpus:
                from training.backend import adapter_hash

                if (
                    dataset_digest(
                        previous_rows["train"],
                        previous_rows["validation"],
                        previous_manifest["policy"],
                        previous_manifest.get("parent"),
                    )
                    != previous_manifest["dataset_sha256"]
                    or evaluation.get("status") != "candidate_evaluated"
                    or evaluation.get("optimizer_steps", 0) <= 0
                    or evaluation.get("adapter_sha256") != adapter_hash(previous_dir / "adapter")
                ):
                    raise ValueError("동일 자료의 이전 학습 완료 근거를 확인할 수 없습니다.")
                result = dict(
                    previous_manifest,
                    status="already_trained_data",
                    reason="정책 변경만으로 같은 자료를 다시 학습하지 않습니다.",
                    requested_policy=policy,
                    token_summary=token_summary,
                    current_selection={
                        "train_examples": len(train),
                        "validation_examples": len(validation),
                        "accepted_targets": len(examples),
                        "rejected_targets": rejected,
                    },
                )
                atomic_json(folder / "latest.json", result)
                return result
    result = {
        "status": "ready" if train and validation else "waiting_for_reviewed_data",
        "dataset_sha256": content_hash,
        "prepared_at": now.isoformat(),
        "train_examples": len(train),
        "validation_examples": len(validation),
        "accepted_targets": len(examples),
        "rejected_targets": rejected,
        "run_dir": str(run_dir.resolve()),
        "policy": policy,
        "token_summary": token_summary,
    }
    if parent:
        result["parent"] = parent
    # Never rewrite a dataset that already has an adapter/evaluation attached.
    if manifest_path.is_file():
        previous = read_json(manifest_path)
        if previous["dataset_sha256"] != content_hash:
            raise ValueError("학습 실행 식별값 충돌입니다.")
        result = dict(previous)
        result["rejected_targets"] = rejected
        result["accepted_targets"] = len(examples)
    else:
        write_lines(run_dir / "train.jsonl", train)
        write_lines(run_dir / "validation.jsonl", validation)
        atomic_json(manifest_path, result)
    atomic_json(folder / "latest.json", result)
    return result


@contextmanager
def exclusive(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "pipeline.lock"
    # A separate OS lock serializes stale-PID reclamation, including concurrent restarts.
    with (folder / "pipeline.guard").open("a+b") as guard:
        if guard.tell() == 0:
            guard.write(b"0")
            guard.flush()
        guard.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise FileExistsError("다른 학습 작업이 실행 중입니다.") from exc
        else:
            import fcntl

            try:
                fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise FileExistsError("다른 학습 작업이 실행 중입니다.") from exc
        try:
            if path.exists():
                pid = int(path.read_text(encoding="utf-8").strip())
                if process_running(pid):
                    raise FileExistsError("기존 학습 프로세스가 실행 중입니다.")
                path.unlink()
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            try:
                os.write(descriptor, str(os.getpid()).encode())
                yield
            finally:
                os.close(descriptor)
                path.unlink(missing_ok=True)
        finally:
            guard.seek(0)
            if os.name == "nt":
                msvcrt.locking(guard.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(guard.fileno(), fcntl.LOCK_UN)


def process_running(pid: int) -> bool:
    if pid <= 0:
        return True
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return ctypes.get_last_error() != 87  # Access denied remains locked.
        try:
            code = wintypes.DWORD()
            return not kernel.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def inspect(data_dir: Path) -> dict[str, Any]:
    folder = data_dir / "training"
    return {
        "policy": tomllib.loads(POLICY.read_text(encoding="utf-8")),
        "records": len(list((data_dir / "판단기록").glob("*.json"))),
        "feedback": len(list((data_dir / "판단기록" / "피드백").glob("*.json"))),
        "targets": len(list((folder / "targets").glob("*.json"))),
        "latest": read_json(folder / "latest.json") if (folder / "latest.json").is_file() else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="로컬 DoRA 학습 후보·평가 도구")
    parser.add_argument(
        "command",
        choices=[
            "status",
            "prepare",
            "train",
            "resume",
            "evaluate",
            "self-test",
            "import-model",
            "compare",
            "activate",
        ],
    )
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--parent-run-dir", type=Path)
    parser.add_argument("--review-report", type=Path)
    args = parser.parse_args()
    if args.command != "prepare" and (args.parent_run_dir or args.review_report):
        parser.error("--parent-run-dir와 --review-report는 prepare에서 사용하세요.")
    data_dir = (args.data_dir or Settings.load().data_dir).resolve()
    now = datetime.now(UTC)
    try:
        if args.command == "status":
            result = inspect(data_dir)
        elif args.command == "self-test":
            from training.backend import self_test

            result = self_test()
        else:
            with exclusive(data_dir / "training"):
                if args.command == "prepare":
                    result = prepare(
                        data_dir, now, parent_run=args.parent_run_dir, review_report=args.review_report
                    )
                else:
                    from training.backend import activate, compare, import_model, resume, train

                    run_dir = args.run_dir
                    if run_dir is None:
                        run_dir = Path(read_json(data_dir / "training" / "latest.json")["run_dir"])
                    run_dir = run_dir.resolve()
                    if not run_dir.is_relative_to(data_dir / "training" / "runs"):
                        raise ValueError("이 저장소에서 만든 학습 실행만 사용할 수 있습니다.")
                    functions = {
                        "train": train,
                        "resume": resume,
                        "evaluate": lambda run: train(run, evaluation_only=True),
                        "import-model": import_model,
                        "compare": compare,
                        "activate": activate,
                    }
                    result = functions[args.command](run_dir)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(
            json.dumps({"status": "failed", "error": str(exc)}, ensure_ascii=False), file=sys.stderr
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

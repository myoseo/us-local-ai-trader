from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import zlib
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError

from .domain import TradingError
from .store import encode, file_lock

MAX_FEEDBACK_BYTES = 3000
# Keep the full most-recent review batch eligible for retrieval. A full-folder
# supervision run can exceed 200 records; lessons() still injects at most three.
MAX_FEEDBACK_FILES = 250
MAX_JSON_BYTES = 1_000_000


class Feedback(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal[1]
    record_id: str = Field(pattern=r"^[A-Z0-9.\-]{1,20}-[a-f0-9]{32}$")
    reviewed_at: AwareDatetime
    verdict: Literal["sound", "needs_improvement", "insufficient_data"]
    assessment: str = Field(min_length=1, max_length=2000)
    lesson: str = Field(min_length=1, max_length=600)
    outcome_status: Literal["not_observed", "open", "closed"]
    outcome_evidence: str = Field(max_length=2000)
    enabled: bool


def read_json(path: Path) -> Any:
    if path.name.endswith(".json.gz"):
        if path.stat().st_size > MAX_JSON_BYTES + 4096:
            raise ValueError("JSON 파일이 너무 큽니다.")
        try:
            with gzip.open(path, "rb") as handle:
                content = handle.read(MAX_JSON_BYTES + 1)
        except (OSError, EOFError, zlib.error) as exc:
            raise ValueError("압축된 원본 판단기록을 읽지 못했습니다.") from exc
        if len(content) > MAX_JSON_BYTES:
            raise ValueError("JSON 파일이 너무 큽니다.")
        return json.loads(content.decode("utf-8-sig"))
    if path.stat().st_size > MAX_JSON_BYTES:
        raise ValueError("JSON 파일이 너무 큽니다.")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(json.dumps(json.loads(encode(value)), ensure_ascii=False, indent=2))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class DecisionMemory:
    def __init__(self, data_dir: Path) -> None:
        self.root = data_dir / "판단기록"
        self.feedback_dir = self.root / "피드백"
        self.archive_dir = self.root / "검토완료"
        self.last_cleanup: dict[str, Any] = {}

    def prepare(self) -> None:
        self.feedback_dir.mkdir(parents=True, exist_ok=True)

    def save(self, filename: str, record: dict[str, Any]) -> None:
        try:
            if Path(filename).name != filename or "\\" in filename:
                raise TradingError("판단기록 파일 이름이 올바르지 않습니다.")
            atomic_json(self.root / filename, record)
        except OSError as exc:
            raise TradingError("판단기록을 저장하지 못해 새 매매제안을 보류합니다.") from exc

    def source(
        self, record_id: str, sources: dict[str, list[Path]] | None = None
    ) -> dict[str, Any]:
        matches = (
            sources.get(record_id, [])
            if sources is not None
            else (
                list(self.root.glob(f"*_{record_id}.json"))
                or list(self.archive_dir.glob(f"*_{record_id}.json.gz"))
            )
        )
        if len(matches) != 1:
            raise ValueError("평가에 연결할 원본 판단기록이 하나여야 합니다.")
        try:
            record = read_json(matches[0])
        except FileNotFoundError:
            # Cleanup can finish after the active source index was built.
            archived = list(self.archive_dir.glob(f"*_{record_id}.json.gz"))
            if len(archived) != 1:
                raise
            record = read_json(archived[0])
        if not isinstance(record, dict) or record.get("record_id") != record_id:
            raise ValueError("원본 판단기록 식별값이 다릅니다.")
        if record.get("analysis_status") not in {"ok", "error"}:
            raise ValueError("완료되지 않은 판단기록은 평가에 사용할 수 없습니다.")
        return record

    def validate_feedback(
        self, path: Path, now: datetime, sources: dict[str, list[Path]] | None = None
    ) -> tuple[Feedback, dict[str, Any]]:
        feedback = Feedback.model_validate_json(path.read_text(encoding="utf-8-sig"))
        source = self.source(feedback.record_id, sources)
        started = datetime.fromisoformat(source["recorded_at"])
        finished = datetime.fromisoformat(source["finished_at"])
        if started.tzinfo is None or finished.tzinfo is None:
            raise ValueError("원본 판단기록의 시간대가 없습니다.")
        if not started <= finished <= feedback.reviewed_at <= now:
            raise ValueError("평가 시각은 판단 완료 이후이며 현재 시각 이하여야 합니다.")
        return feedback, source

    def import_feedback(self, path: Path, now: datetime) -> Path:
        try:
            if path.stat().st_size > 20000:
                raise ValueError("평가 파일이 너무 큽니다.")
            feedback, _ = self.validate_feedback(path, now)
            content = feedback.model_dump(mode="json")
            digest = hashlib.sha256(encode(content).encode("utf-8")).hexdigest()[:16]
            target = self.feedback_dir / f"{feedback.record_id}.json"
            self.prepare()
            atomic_json(target, content)
            logging.getLogger(__name__).info(
                "피드백 반영 준비: %s (%s)", feedback.record_id, digest
            )
            self.last_cleanup = self.cleanup_reviewed(now)
            return target
        except ValidationError as exc:
            raise TradingError(
                "피드백을 가져오지 못했습니다: 평가 JSON 형식을 확인하세요."
            ) from exc
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise TradingError(f"피드백을 가져오지 못했습니다: {exc}") from exc

    def cleanup_reviewed(self, now: datetime, *, running: bool = False) -> dict[str, Any]:
        """Archive verified reviews. `running` requires ownership of the runner's run.lock."""
        result: dict[str, Any] = {"archived": [], "failed": [], "deferred": False}
        try:
            self.prepare()
            # Older runners cannot read archives. Wait for their natural shutdown;
            # updated runners invoke this while holding this same lock themselves.
            with nullcontext() if running else file_lock(self.root.parent / "run.lock"):
                for feedback_path in self.feedback_dir.glob("*.json"):
                    try:
                        if feedback_path.stat().st_size > 20000:
                            raise ValueError("평가 파일이 너무 큽니다.")
                        feedback, source = self.validate_feedback(feedback_path, now)
                        if (
                            source["analysis_status"] != "ok"
                            or feedback.verdict == "insufficient_data"
                        ):
                            continue
                        paths = list(self.root.glob(f"*_{feedback.record_id}.json"))
                        if not paths:
                            continue
                        [original] = paths
                        self._archive(original, source)
                        result["archived"].append(feedback.record_id)
                    except (OSError, ValueError, KeyError, TypeError, EOFError):
                        result["failed"].append(feedback_path.name)
                        logging.getLogger(__name__).warning(
                            "검토완료 기록 정리를 보류합니다: %s", feedback_path.name
                        )
        except TradingError:
            result["deferred"] = True
        except OSError:
            result["failed"].append("판단기록 폴더")
        return result

    def _archive(self, original: Path, source: dict[str, Any]) -> None:
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        target = self.archive_dir / (original.name + ".gz")
        if (
            original.is_symlink()
            or target.is_symlink()
            or original.resolve().parent != self.root.resolve()
            or self.archive_dir.is_symlink()
            or target.resolve().parent != self.archive_dir.resolve()
        ):
            raise ValueError("검토완료 정리 경로가 원본 폴더 범위를 벗어났습니다.")
        content = original.read_bytes()
        if len(content) > MAX_JSON_BYTES or json.loads(content.decode("utf-8-sig")) != source:
            raise ValueError("검토 후 원본이 변경되었습니다.")
        if target.exists():
            with gzip.open(target, "rb") as handle:
                if handle.read(MAX_JSON_BYTES + 1) != content:
                    raise ValueError("보관된 원본과 내용이 다릅니다.")
        else:
            temporary: Path | None = None
            try:
                with NamedTemporaryFile(
                    dir=self.archive_dir, suffix=".tmp", delete=False
                ) as handle:
                    temporary = Path(handle.name)
                    handle.write(gzip.compress(content, mtime=0))
                    handle.flush()
                    os.fsync(handle.fileno())
                with gzip.open(temporary, "rb") as handle:
                    if handle.read(MAX_JSON_BYTES + 1) != content:
                        raise ValueError("원본 보관 검증에 실패했습니다.")
                os.replace(temporary, target)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        if original.read_bytes() != content:
            raise ValueError("보관 도중 원본이 변경되었습니다.")
        original.unlink()

    def lessons(
        self, style: str, mode: str, symbols: set[str], now: datetime
    ) -> list[dict[str, Any]]:
        selected: list[tuple[bool, datetime, dict[str, Any]]] = []
        # One imported review per record; scan the most recently imported revisions first.
        try:
            paths = sorted(self.feedback_dir.glob("*.json"), key=lambda p: p.stat().st_mtime_ns)
            if not paths:
                return []
            sources: dict[str, list[Path]] = {}
            for record_path in self.archive_dir.glob("*.json.gz"):
                record_id = record_path.name.removesuffix(".json.gz").rsplit("_", 1)[-1]
                sources.setdefault(record_id, []).append(record_path)
            active: dict[str, list[Path]] = {}
            for record_path in self.root.glob("*.json"):
                record_id = record_path.stem.rsplit("_", 1)[-1]
                active.setdefault(record_id, []).append(record_path)
            sources.update(active)
        except OSError:
            logging.getLogger(__name__).warning("피드백 폴더를 읽지 못해 이번 판단에서 제외합니다.")
            return []
        for path in reversed(paths[-MAX_FEEDBACK_FILES:]):
            try:
                if path.stat().st_size > 20000:
                    raise ValueError("평가 파일이 너무 큽니다.")
                feedback, source = self.validate_feedback(path, now, sources)
                if not feedback.enabled or source["trading_style"] != style:
                    continue
                if (source["mode"] == "demo") != (mode == "demo"):
                    continue
                lesson = {
                    "record_id": feedback.record_id,
                    "reviewed_at": feedback.reviewed_at.isoformat(),
                    "verdict": feedback.verdict,
                    "lesson": feedback.lesson,
                }
                selected.append((source["symbol"] in symbols, feedback.reviewed_at, lesson))
            except (OSError, ValueError, KeyError, TypeError, EOFError, ValidationError):
                logging.getLogger(__name__).warning("사용할 수 없는 피드백 제외: %s", path.name)
        selected.sort(key=lambda item: (item[0], item[1]), reverse=True)
        result: list[dict[str, Any]] = []
        seen_lessons: set[str] = set()
        for _, _, lesson in selected:
            lesson_text = str(lesson.get("lesson") or "").strip()
            if not lesson_text or lesson_text in seen_lessons:
                continue
            if len(encode([*result, lesson]).encode("utf-8")) <= MAX_FEEDBACK_BYTES:
                result.append(lesson)
                seen_lessons.add(lesson_text)
            if len(result) == 3:
                break
        return result

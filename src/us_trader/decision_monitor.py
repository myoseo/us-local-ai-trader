from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .config import ledger_directory
from .decision_memory import read_json
from .domain import KOREA, UTC_ZONE, TradingError

if TYPE_CHECKING:
    import tkinter as tk

MODES = {"paper": "모의투자", "live": "실거래", "demo": "합성 데모"}
STYLES = {"swing": "스윙", "day": "단타"}
STATES = {
    "ok": "점검 완료",
    "market_closed": "정규장 대기",
    "blocked": "확인 필요",
    "day_exiting": "단타 청산 중",
    "day_flat": "단타 보유 없음",
    "waiting_for_cancel": "취소 확인 중",
    "waiting_for_next_check": "다음 점검 대기",
    "waiting_for_day_check": "단타 점검 후 스윙 분석 예정",
    "paused_for_day_close": "단타 마감 처리 우선",
    "no_candidates": "분석 후보 없음",
    "no_day_setups": "단타 진입 신호 없음",
    "waiting_for_opening_range": "개장범위 확인 대기",
    "day_entry_window_closed": "단타 신규 진입 종료",
    "collecting_data": "종목 자료 수집 중",
    "candidates_ready": "후보 선정 완료 · 분석 준비",
}


def local_time(value: object) -> str:
    if not isinstance(value, str):
        return "—"
    try:
        moment = datetime.fromisoformat(value)
        if moment.tzinfo is None:
            return "시각 확인 필요"
        return moment.astimezone(KOREA).strftime("%m/%d %H:%M:%S")
    except ValueError:
        return "시각 확인 필요"


def judgment_label(record: dict[str, Any]) -> str:
    status, kind = record.get("analysis_status"), record.get("judgment_kind")
    if status == "pending":
        return "분석 중"
    if status == "error":
        return "분석 오류"
    if kind == "ranking_only":
        return "후보 평가"
    if kind == "omitted_hold":
        return "제안 생략·유지"
    return {"buy": "매수 제안", "sell": "매도 제안", "hold": "보유 제안"}.get(
        str((record.get("judgment") or {}).get("action")), "확인 필요"
    )


def reason(record: dict[str, Any]) -> str:
    if record.get("analysis_status") == "pending":
        return "AI가 후보와 매매제안을 분석하고 있습니다."
    if record.get("analysis_status") == "error":
        return str(record.get("error") or "분석 완료 정보를 확인하지 못했습니다.")
    if record.get("judgment_kind") == "ranking_only":
        for request in record.get("requests", []):
            if request.get("stage") == "Ranking":
                try:
                    scores = json.loads(request.get("response") or "{}").get("scores", [])
                    for score in scores:
                        if score.get("symbol") == record.get("symbol"):
                            return str(score.get("reason") or "최종 매매제안 대상에 들지 않음")
                except (ValueError, TypeError, AttributeError):
                    pass
        return "후보 순위만 평가했습니다. 최종 매매제안 대상에 들지 않았습니다."
    return str((record.get("judgment") or {}).get("reason") or "판단 이유 없음")


@dataclass
class Feed:
    records: list[dict[str, Any]]
    total: int
    unreadable: int
    reports: dict[str, Any]
    heartbeat: str | None
    stale: bool
    error: str | None


class DecisionFeed:
    """Only reads saved files; never opens a broker, model, or trading database."""

    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir
        self.root = data_dir / "판단기록"
        self.cache: dict[Path, tuple[int, int, dict[str, Any]]] = {}

    def read(self, mode: str, now: datetime, *, limit: int = 200) -> Feed:
        if mode not in MODES:
            raise ValueError("알 수 없는 기록 모드입니다.")
        unreadable = 0
        files: list[tuple[int, Path, int]] = []
        try:
            for path in self.root.glob(f"*_{mode}_*.json"):
                try:
                    stat = path.stat()
                    files.append((stat.st_mtime_ns, path, stat.st_size))
                except OSError:
                    unreadable += 1
        except OSError:
            unreadable += 1
        files.sort(key=lambda item: (item[0], item[1].name), reverse=True)
        records: list[dict[str, Any]] = []
        retained: dict[Path, tuple[int, int, dict[str, Any]]] = {}
        for modified, path, size in files[:limit]:
            try:
                cached = self.cache.get(path)
                if cached is not None and cached[:2] == (modified, size):
                    record = cached[2]
                else:
                    record = read_json(path)
                    if not isinstance(record, dict) or record.get("mode") != mode:
                        raise ValueError("기록 모드 또는 형식이 다릅니다.")
                    if not isinstance(record.get("record_id"), str):
                        raise ValueError("기록 식별값이 없습니다.")
                    if not isinstance(record.get("input"), dict):
                        raise ValueError("판단 입력이 없습니다.")
                    if record.get("judgment") is not None and not isinstance(
                        record["judgment"], dict
                    ):
                        raise ValueError("판단 형식이 다릅니다.")
                record = {**record, "_file": str(path.resolve())}
                records.append(record)
                retained[path] = (modified, size, record)
            except (OSError, ValueError, TypeError):
                unreadable += 1
        self.cache = retained
        reports, heartbeat, error = self._operation(mode)
        stale = True
        if heartbeat:
            try:
                moment = datetime.fromisoformat(heartbeat)
                if moment.tzinfo is not None:
                    stale = not 0 <= (now - moment).total_seconds() <= 90
            except ValueError:
                pass
        return Feed(records, len(files), unreadable, reports, heartbeat, stale, error)

    def _operation(self, mode: str) -> tuple[dict[str, Any], str | None, str | None]:
        directory = ledger_directory(self.data_dir, mode)
        if mode == "paper" and not directory.exists():
            directory = self.data_dir / "paper"
        reports: dict[str, Any] = {}
        heartbeat: str | None = None
        error: str | None = None
        try:
            snapshot = read_json(directory / "portfolio.json")
            if isinstance(snapshot, dict) and snapshot.get("mode") == mode:
                reports = snapshot.get("reports") or {}
                heartbeat = snapshot.get("updated_at")
                error = snapshot.get("error")
        except (OSError, ValueError, TypeError):
            pass
        try:
            with (directory / "events.jsonl").open("rb") as handle:
                handle.seek(0, 2)
                size = handle.tell()
                handle.seek(max(0, size - 65536))
                if size > 65536:
                    handle.readline()
                lines = handle.read().decode("utf-8").splitlines()
            for line in reversed(lines):
                try:
                    event = json.loads(line)
                    at = event.get("at")
                    if not isinstance(at, str):
                        continue
                    moment = datetime.fromisoformat(at)
                    previous = datetime.fromisoformat(heartbeat) if heartbeat else None
                    if moment.tzinfo is None or (previous and moment <= previous):
                        continue
                    if event.get("event") == "cycle":
                        report = {
                            "status": event.get("status"),
                            "skipped": event.get("skipped", []),
                        }
                        return {"single": report}, at, None
                    if event.get("event") == "combined_cycle":
                        return event.get("reports") or {}, at, None
                    if event.get("event") in {"blocked", "combined_blocked"}:
                        return {}, at, event.get("message")
                    if event.get("event") == "scan_progress":
                        return {"single": {"status": "collecting_data"}}, at, None
                    if event.get("event") == "scan":
                        return {"single": {"status": "candidates_ready"}}, at, None
                except (ValueError, TypeError, AttributeError):
                    continue
        except (OSError, UnicodeError):
            pass
        return reports, heartbeat, error


class NewJudgments:
    def __init__(self) -> None:
        self.seen: dict[str, dict[str, str]] = {}

    def update(self, mode: str, records: list[dict[str, Any]]) -> int:
        previous = self.seen.get(mode)
        current = {r["record_id"]: str(r.get("analysis_status")) for r in records}
        completed = 0
        if previous is not None:
            completed = sum(
                status in {"ok", "error"} and previous.get(record_id) not in {"ok", "error"}
                for record_id, status in current.items()
            )
        self.seen[mode] = {**(previous or {}), **current}
        return completed


def launch_monitor(data_dir: Path, mode: str) -> None:
    executable = Path(sys.executable)
    if sys.platform == "win32" and executable.with_name("pythonw.exe").exists():
        executable = executable.with_name("pythonw.exe")
    subprocess.Popen(
        [
            str(executable),
            "-m",
            "us_trader",
            "monitor",
            "--mode",
            mode,
            "--data-dir",
            str(data_dir.resolve()),
        ],
        cwd=Path.cwd(),
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
    )


class DecisionMonitor:
    def __init__(self, root: tk.Tk, data_dir: Path, mode: str = "paper") -> None:
        import tkinter as tk
        from tkinter import ttk

        self.root, self.data_dir = root, data_dir
        self.feed, self.notifications = DecisionFeed(data_dir), NewJudgments()
        self.mode = tk.StringVar(root, mode)
        self.style_filter = tk.StringVar(root, "전체 방식")
        self.sound = tk.BooleanVar(root, False)
        self.status = tk.StringVar(root)
        self.freshness = tk.StringVar(root)
        self.notice = tk.StringVar(root, "새 판단이 완료되면 이곳에 표시합니다.")
        self.empty = tk.StringVar(root)
        self.counts = tk.StringVar(root)
        self.rows: dict[str, dict[str, Any]] = {}
        self.rendered: list[tuple[object, ...]] = []
        root.title("실시간 판단 기록 · 미국 주식")
        root.geometry("1180x800")
        root.minsize(920, 720)
        root.configure(background="#f3f5f8")
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TFrame", background="#f3f5f8")
        style.configure("TLabel", background="#f3f5f8", font=("맑은 고딕", 10))
        style.configure("Title.TLabel", font=("맑은 고딕", 21, "bold"), foreground="#172b4d")
        style.configure("Status.TLabel", font=("맑은 고딕", 12, "bold"), foreground="#2453a6")
        style.configure("Treeview", font=("맑은 고딕", 10), rowheight=32)
        style.configure("Treeview.Heading", font=("맑은 고딕", 10, "bold"))
        panel = ttk.Frame(root, padding=24)
        panel.pack(fill="both", expand=True)
        header = ttk.Frame(panel)
        header.pack(fill="x")
        ttk.Label(header, text="실시간 판단 기록", style="Title.TLabel").pack(side="left")
        ttk.Button(header, text="기록 폴더 열기", command=self.open_folder).pack(side="right")
        ttk.Label(panel, text="모의투자와 실거래를 구분해서 확인합니다 · 2초마다 자동 갱신").pack(
            anchor="w", pady=(4, 18)
        )
        controls = ttk.Frame(panel)
        controls.pack(fill="x")
        for key, label in MODES.items():
            ttk.Radiobutton(
                controls, text=label, value=key, variable=self.mode, command=self.change_mode
            ).pack(side="left", padx=(0, 18))
        combo = ttk.Combobox(
            controls,
            textvariable=self.style_filter,
            values=("전체 방식", "스윙", "단타"),
            state="readonly",
            width=12,
        )
        combo.pack(side="left", padx=10)
        combo.bind("<<ComboboxSelected>>", lambda _event: self.refresh())
        ttk.Checkbutton(controls, text="새 판단 소리", variable=self.sound).pack(side="right")
        ttk.Label(panel, textvariable=self.status, style="Status.TLabel", wraplength=1080).pack(
            anchor="w", pady=(18, 5)
        )
        ttk.Label(panel, textvariable=self.freshness).pack(anchor="w")
        ttk.Label(panel, textvariable=self.notice, foreground="#126548").pack(
            anchor="w", pady=(9, 5)
        )
        ttk.Label(panel, textvariable=self.counts).pack(anchor="w", pady=(3, 10))
        table_frame = ttk.Frame(panel)
        table_frame.pack(fill="both", expand=True)
        columns = ("time", "style", "symbol", "action", "fraction", "reason")
        self.table = ttk.Treeview(table_frame, columns=columns, show="headings", height=5)
        for key, title, width in zip(
            columns,
            ("판단 시각 · 한국", "방식", "종목", "판단", "비중", "판단 이유"),
            (130, 65, 90, 120, 65, 520),
            strict=True,
        ):
            self.table.heading(key, text=title)
            self.table.column(key, width=width, minwidth=50, stretch=key == "reason")
        scrollbar = ttk.Scrollbar(table_frame, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scrollbar.set)
        self.table.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.table.tag_configure("buy", foreground="#2453a6")
        self.table.tag_configure("sell", foreground="#b02e45")
        self.table.tag_configure("error", foreground="#a55312")
        self.table.bind("<<TreeviewSelect>>", lambda _event: self.show_detail())
        ttk.Label(panel, textvariable=self.empty, wraplength=1080).pack(anchor="w", pady=(8, 3))
        detail_header = ttk.Frame(panel)
        detail_header.pack(fill="x", pady=(8, 5))
        ttk.Label(
            detail_header, text="선택한 판단의 상세 내용", font=("맑은 고딕", 11, "bold")
        ).pack(side="left")
        ttk.Button(detail_header, text="원본 파일 열기", command=self.open_record).pack(
            side="right"
        )
        detail_frame = ttk.Frame(panel)
        detail_frame.pack(fill="x")
        self.detail = tk.Text(
            detail_frame,
            height=5,
            wrap="word",
            font=("맑은 고딕", 10),
            background="white",
            foreground="#20314d",
            relief="flat",
            padx=14,
            pady=10,
        )
        self.detail.pack(side="left", fill="both", expand=True)
        detail_scroll = ttk.Scrollbar(detail_frame, orient="vertical", command=self.detail.yview)
        self.detail.configure(yscrollcommand=detail_scroll.set)
        detail_scroll.pack(side="right", fill="y")
        self.set_detail("목록에서 종목을 선택하면 판단 이유와 당시 가격·지표를 볼 수 있습니다.")
        ttk.Label(
            panel,
            text="매매제안과 실제 주문·체결은 별개입니다. 이 창을 닫아도 자동매매 실행 창은 계속 동작합니다.",
            foreground="#66758a",
        ).pack(anchor="w", pady=(10, 0))
        self.refresh()
        root.after(2000, self.tick)

    def change_mode(self) -> None:
        self.notice.set("선택한 모드의 새 판단이 완료되면 이곳에 표시합니다.")
        self.rendered = []
        self.refresh()

    def tick(self) -> None:
        self.refresh()
        self.root.after(2000, self.tick)

    def refresh(self) -> None:
        now, mode = datetime.now(UTC_ZONE), self.mode.get()
        try:
            feed = self.feed.read(mode, now)
            self._render(feed, mode, now)
        except (OSError, ValueError, TypeError, KeyError):
            self.status.set("기록을 읽지 못했습니다. 2초 뒤 다시 확인합니다.")

    def _render(self, feed: Feed, mode: str, now: datetime) -> None:
        states = [
            f"{STYLES.get(key, '실행')}: {STATES.get(report.get('status'), '상태 확인 중')}"
            for key, report in feed.reports.items()
        ]
        if feed.error:
            states.append(f"확인 필요: {feed.error}")
        self.status.set(
            f"{MODES[mode]}  ·  " + ("  /  ".join(states) or "아직 운영 기록이 없습니다")
        )
        fresh = (
            "최근 운영 기록 확인됨"
            if not feed.stale
            else "운영 기록 갱신 대기 · 실행 창을 확인하세요"
        )
        self.freshness.set(
            f"화면 확인 {now.astimezone(KOREA):%H:%M:%S}  ·  "
            f"마지막 운영 기록 {local_time(feed.heartbeat)}  ·  {fresh}"
        )
        completed = self.notifications.update(mode, feed.records)
        if completed:
            self.notice.set(
                f"{now.astimezone(KOREA):%H:%M:%S}  새 분석 완료 {completed}건 · 아래 목록에 반영했습니다."
            )
            if self.sound.get():
                self.root.bell()
        records = [
            r
            for r in feed.records
            if self.style_filter.get() == "전체 방식"
            or STYLES.get(str(r.get("trading_style"))) == self.style_filter.get()
        ]
        actions = [(r.get("judgment") or {}).get("action") for r in records]
        pending = sum(r.get("analysis_status") == "pending" for r in records)
        errors = sum(r.get("analysis_status") == "error" for r in records)
        self.counts.set(
            f"최근 {len(records)}건 / 저장 파일 {feed.total}개   ·   매수 {actions.count('buy')}"
            f"   매도 {actions.count('sell')}   보유·유지 {actions.count('hold')}"
            f"   분석 중 {pending}   오류 {errors}"
            + (f"   · 읽기 재시도 {feed.unreadable}개" if feed.unreadable else "")
        )
        if records:
            self.empty.set("")
        elif mode == "demo":
            self.empty.set(
                "아직 합성 데모 판단이 없습니다. 합성 데모를 실행하면 표시됩니다. 실제 시세 기록과 구분합니다."
            )
        else:
            self.empty.set(
                f"아직 표시할 {MODES[mode]} 판단이 없습니다. 장중 AI 분석이 시작되면 자동으로 나타납니다. "
                "장 대기는 매매 판단으로 기록하지 않습니다."
            )
        rows: dict[str, dict[str, Any]] = {}
        rendered: list[tuple[object, ...]] = []
        for record in records:
            record_id = record["record_id"]
            rows[record_id] = record
            proposal = record.get("judgment") or {}
            fraction = proposal.get("fraction")
            values = (
                local_time(record.get("finished_at") or record.get("recorded_at")),
                STYLES.get(str(record.get("trading_style")), "—"),
                record.get("symbol", "—"),
                judgment_label(record),
                f"{float(fraction) * 100:g}%" if fraction is not None else "—",
                reason(record).replace("\n", " "),
            )
            rendered.append((record_id, *values))
        self.rows = rows
        if rendered != self.rendered:
            selected = self.table.selection()
            for item in self.table.get_children():
                self.table.delete(item)
            for row in rendered:
                record_id = str(row[0])
                record = rows[record_id]
                tag = (
                    "error"
                    if record.get("analysis_status") == "error"
                    else (record.get("judgment") or {}).get("action", "")
                )
                self.table.insert("", "end", iid=record_id, values=row[1:], tags=(tag,))
            if selected and selected[0] in rows:
                self.table.selection_set(selected[0])
            elif rendered:
                self.table.selection_set(str(rendered[0][0]))
            else:
                self.set_detail("선택한 모드에 아직 판단기록이 없습니다.")
            self.rendered = rendered
            self.show_detail()

    def set_detail(self, text: str) -> None:
        self.detail.configure(state="normal")
        self.detail.delete("1.0", "end")
        self.detail.insert("1.0", text)
        self.detail.configure(state="disabled")

    def show_detail(self) -> None:
        selected = self.table.selection()
        if not selected or selected[0] not in self.rows:
            return
        record = self.rows[selected[0]]
        candidate = record.get("input", {}).get("candidate") or {}
        proposal = record.get("judgment") or {}
        basis = "가용 현금" if proposal.get("action") == "buy" else "보유 수량"
        fraction = proposal.get("fraction")
        allocation = f" · {basis}의 {float(fraction) * 100:g}%" if fraction is not None else ""
        self.set_detail(
            f"{MODES.get(str(record.get('mode')), '—')} · {STYLES.get(str(record.get('trading_style')), '—')} · "
            f"{record.get('symbol')} · {judgment_label(record)}{allocation}\n"
            f"판단 이유: {reason(record)}\n"
            f"당시 현재가 ${candidate.get('current_price') or '—'} "
            f"({local_time(candidate.get('current_at'))} KST) · 완료 일봉 {candidate.get('as_of', '—')}\n"
            f"종가 ${candidate.get('close', '—')} · 20일 평균 ${candidate.get('sma20', '—')} · "
            f"60일 평균 ${candidate.get('sma60', '—')}\n"
            f"모델 {record.get('model', '—')} · 적용 지침 {record.get('strategy_profile', '—')} · "
            f"참고한 피드백 {len(record.get('feedback_used') or [])}개\n"
            "이 내용은 매매제안입니다. 주문 접수·체결·손익은 별도 장부에서 확인합니다."
        )

    def open_folder(self) -> None:
        try:
            self.feed.root.mkdir(parents=True, exist_ok=True)
            self._open(self.feed.root)
        except OSError:
            self.notice.set("기록 폴더를 열지 못했습니다. 저장 위치와 폴더 권한을 확인하세요.")

    def open_record(self) -> None:
        selected = self.table.selection()
        if selected and selected[0] in self.rows:
            self._open(Path(self.rows[selected[0]]["_file"]))

    def _open(self, path: Path) -> None:
        try:
            if sys.platform == "win32":
                os.startfile(str(path.resolve()))
            else:
                import webbrowser

                webbrowser.open(path.resolve().as_uri())
        except OSError:
            self.notice.set("파일을 열지 못했습니다. 기록 폴더에서 직접 확인하세요.")


def show_monitor(data_dir: Path, mode: str = "paper") -> None:
    try:
        import tkinter as tk
    except ImportError as exc:
        raise TradingError(
            "실시간 확인 창 구성 요소가 없습니다. Python Tk 설치를 확인하세요."
        ) from exc
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise TradingError("실시간 판단 확인 창을 열지 못했습니다.") from exc
    try:
        DecisionMonitor(root, data_dir, mode)
        root.mainloop()
    finally:
        root.destroy()

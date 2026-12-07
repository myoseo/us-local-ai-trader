from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import webbrowser
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

from dotenv import set_key

from .config import Settings, ledger_directory
from .credentials import read_credentials
from .dashboard import write_dashboard
from .decision_memory import DecisionMemory
from .decision_monitor import launch_monitor, show_monitor
from .domain import (
    UTC_ZONE,
    Account,
    Advisor,
    ApiError,
    Broker,
    Candidate,
    Market,
    Plan,
    TradingError,
)
from .engine import Trader
from .ollama import Ollama
from .paper import DemoMarket, PaperBroker
from .portfolio import Portfolio
from .store import Store, encode
from .toss import Toss


class DemonstrationAdvisor:
    """합성 시세·주문 경로 점검 전용. 실제 시세/계좌에서는 선택할 수 없다."""

    def propose(
        self, candidates: list[Candidate], account: Account, *, deadline: datetime | None = None
    ) -> Plan:
        return Plan.model_validate(
            {
                "proposals": [
                    {
                        "symbol": "DEMOA",
                        "action": "buy",
                        "fraction": 0.25,
                        "reason": "합성 데이터에서 실행 흐름을 점검하는 고정 제안",
                    }
                ]
            }
        )


def now() -> datetime:
    return datetime.now(UTC_ZONE)


def show(value: object) -> None:
    print(encode(value))


@contextmanager
def resources(
    settings: Settings,
    mode: str,
    *,
    demo: bool = False,
    fixture_ai: bool = False,
    read_only: bool = False,
) -> Iterator[tuple[Trader | Portfolio, Ollama]]:
    both = settings.trading_style == "both"
    demo_dir = "demo-both" if both else "demo-day" if settings.trading_style == "day" else "demo"
    store = Store(ledger_directory(settings.data_dir, demo_dir if demo else mode))
    record_mode = "demo" if demo else mode
    ai = Ollama(
        replace(settings, trading_style="swing") if both else settings, mode=record_mode
    )
    day_ai = (
        Ollama(replace(settings, trading_style="day"), mode=record_mode) if both else None
    )
    api: Toss | None = None
    portfolio: Portfolio | None = None
    try:
        market: Market
        broker: Broker
        advisor: Advisor = ai
        if demo:
            market = DemoMarket(now)
            broker = PaperBroker(store, now)
            if fixture_ai:
                advisor = DemonstrationAdvisor()
        else:
            settings.require_toss()
            api = Toss(settings, read_only=read_only or mode == "paper")
            market = api
            broker = api if mode == "live" else PaperBroker(
                store, now, cash_source=api.cash_buying_power, identity="paper:" + api.identity
            )
        if both:
            advisors: dict[str, Advisor] = {
                "swing": advisor,
                "day": advisor if fixture_ai else day_ai or ai,
            }
            portfolio = Portfolio(market, broker, advisors, store, settings, now)
            yield portfolio, ai
        else:
            yield Trader(market, broker, advisor, store, settings, now), ai
    finally:
        if portfolio:
            portfolio.close()
        store.close()
        ai.close()
        if day_ai:
            day_ai.close()
        if api:
            api.close()


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="미국 주식 로컬 AI 자동매매")
    commands = result.add_subparsers(dest="command", required=True)
    doctor_command = commands.add_parser(
        "doctor", help="Ollama·모델·토스 설정 상태 확인 (주문 없음)"
    )
    doctor_command.add_argument("--style", choices=("swing", "day", "both"))
    commands.add_parser("accounts", help="토스 계좌 식별값 조회 (주문 없음)")
    configure_command = commands.add_parser(
        "configure", help="로컬 입력창에서 토스 키를 저장하고 조회 연결 확인"
    )
    configure_command.add_argument(
        "--console", action="store_true", help="별도 창 대신 콘솔 숨김 입력 사용"
    )
    skill_command = commands.add_parser("skills", help="설치된 스킬과 현재 판단 지침 확인")
    skill_command.add_argument("--style", choices=("swing", "day", "both"))
    records = commands.add_parser("records", help="판단기록 폴더 위치 확인 (주문 없음)")
    records.add_argument("--open", action="store_true", help="판단기록 폴더 열기")
    monitor = commands.add_parser("monitor", help="모의·실거래 판단을 실시간 확인 (주문 없음)")
    monitor.add_argument("--mode", choices=("paper", "live", "demo"), default="paper")
    monitor.add_argument("--data-dir", type=Path, help="확인할 기록 폴더의 상위 경로")
    feedback = commands.add_parser("feedback", help="검토한 평가 JSON을 이후 판단에 참고")
    feedback.add_argument("file", type=Path)
    demo = commands.add_parser("demo", help="합성 시세와 모의 계좌로 한 주기 실행")
    demo.add_argument("--fixture-ai", action="store_true", help="모델 없이 합성 실행 경로만 점검")
    demo.add_argument("--style", choices=("swing", "day", "both"))
    for name, description in (
        ("status", "두 전략의 잔액·보유·손익 조회 (주문 없음)"),
        ("dashboard", "저장된 전략 현황 화면 열기 (주문 없음)"),
    ):
        view = commands.add_parser(name, help=description)
        view.add_argument("--mode", choices=("paper", "live"), default="paper")
    for name, help_text in [
        ("scan", "미국 종목·일봉을 수집해 분석 후보 준비"),
        ("once", "계좌 동기화 후 매매 한 주기 실행"),
        ("run", "켜진 동안 정규장에 반복 실행 (Ctrl+C로 중지)"),
        ("history", "저장된 주문·체결 기록 조회"),
        ("plans", "저장된 단타 청산 기준·목표 조회"),
        ("adopt", "확인한 수동 거래·기업행사 후 현재 보유량을 기준으로 채택"),
        ("cancel", "프로그램이 접수한 미체결 주문 취소"),
        ("resolve", "토스 내역과 대조한 미확인 주문 의도 해결"),
    ]:
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--mode", choices=("paper", "live"), default="paper")
        command.add_argument("--style", choices=("swing", "day", "both"))
        if name == "run":
            command.add_argument("--monitor", action="store_true", help="실시간 판단 확인 창 함께 열기")
        if name == "cancel":
            command.add_argument("order_id")
        elif name == "resolve":
            command.add_argument("intent_id")
            group = command.add_mutually_exclusive_group(required=True)
            group.add_argument("--order-id")
            group.add_argument(
                "--not-submitted",
                action="store_true",
                help="토스에서 접수되지 않았음을 직접 확인한 경우만 사용",
            )
    return result


def doctor(settings: Settings) -> int:
    summary: dict[str, object] = {"python": sys.version.split()[0], "실주문": "실행하지 않음"}
    ai = Ollama(settings)
    try:
        summary["Ollama"] = ai.health()
    except TradingError as exc:
        summary["Ollama"] = str(exc)
    finally:
        ai.close()
    if settings.client_id and settings.client_secret:
        api = Toss(settings)
        try:
            store = Store(settings.data_dir / "diagnostic")
            try:
                with store.exclusive():
                    summary["계좌목록"] = api.accounts()
                    if settings.account_seq:
                        summary["계좌"] = asdict(api.account())
                        summary["미체결주문수"] = len(api.open_orders())
            finally:
                store.close()
        except TradingError as exc:
            summary["토스"] = str(exc)
        finally:
            api.close()
    else:
        summary["토스"] = ".env의 TOSS_CLIENT_ID, TOSS_CLIENT_SECRET, TOSS_ACCOUNT_SEQ 설정 대기"
    show(summary)
    return 0


def configure(settings: Settings, *, console: bool = False) -> int:
    print("토스 연결 설정 — 주문은 실행하지 않습니다.")
    if not console and sys.platform == "win32":
        print("별도 입력창에서 키를 붙여넣으세요.")
    client_id, client_secret = read_credentials(console=console)
    if not client_id or not client_secret:
        raise TradingError("두 값을 모두 입력해야 합니다. 설정을 저장하지 않았습니다.")
    pending = replace(settings, client_id=client_id, client_secret=client_secret, account_seq="")
    api = Toss(pending)
    store = Store(settings.data_dir / "diagnostic")
    try:
        with store.exclusive():
            accounts = [r for r in api.accounts() if r["accountType"] == "BROKERAGE"]
            if not accounts:
                raise TradingError("연결할 종합매매 계좌가 없습니다.")
            if len(accounts) == 1:
                chosen = accounts[0]
            else:
                print("연결할 계좌의 번호를 선택하세요. 아래 번호는 목록 순번입니다.")
                for index, account in enumerate(accounts, 1):
                    print(f"{index}. {account['accountNo']}")
                selection = input("목록 번호: ").strip()
                if not selection.isdigit() or not 1 <= int(selection) <= len(accounts):
                    raise TradingError("올바른 목록 번호를 선택하세요.")
                chosen = accounts[int(selection) - 1]
            api.settings = replace(pending, account_seq=str(chosen["accountSeq"]))
            connected = api.account()
            env_path = Path.cwd() / ".env"
            if not env_path.exists():
                template = Path.cwd() / ".env.example"
                env_path.write_text(
                    template.read_text(encoding="utf-8") if template.exists() else "",
                    encoding="utf-8",
                )
            for key, value in {
                "TOSS_CLIENT_ID": client_id,
                "TOSS_CLIENT_SECRET": client_secret,
                "TOSS_ACCOUNT_SEQ": str(chosen["accountSeq"]),
            }.items():
                set_key(str(env_path), key, value, quote_mode="always", encoding="utf-8")
            print(f"연결 성공: {chosen['accountNo']}, 미국 보유종목 {len(connected.positions)}개")
            print(
                "키와 계좌 식별값을 이 폴더의 .env에 저장했습니다. 실제 주문은 실행하지 않았습니다."
            )
    except ApiError as exc:
        if exc.status == 401:
            raise TradingError(
                "토스 인증이 거절됐습니다. 재발급했다면 같은 발급 건의 Client ID와 Secret을 둘 다 다시 입력하세요. 기존 설정은 유지했습니다."
            ) from exc
        raise
    finally:
        api.close()
        store.close()
    return 0


def execute(arguments: argparse.Namespace, settings: Settings) -> int:
    command = arguments.command
    if getattr(arguments, "style", None):
        settings = replace(settings, trading_style=arguments.style)
    if command == "monitor":
        show_monitor(arguments.data_dir or settings.data_dir, arguments.mode)
        return 0
    if command in {"records", "feedback"}:
        memory = DecisionMemory(settings.data_dir)
        if command == "feedback":
            target = memory.import_feedback(arguments.file, now())
            show({"피드백파일": str(target.resolve()), "적용": "활성 평가만 이후 관련 AI 판단에서 참고",
                  "기록정리": memory.last_cleanup})
        else:
            memory.prepare()
            if arguments.open:
                if sys.platform == "win32":
                    os.startfile(str(memory.root.resolve()))
                else:
                    webbrowser.open(memory.root.resolve().as_uri())
            show({"판단기록": str(memory.root.resolve()), "피드백": str(memory.feedback_dir.resolve())})
        return 0
    if command == "skills":
        root = Path.cwd() / "vendor" / "day-trader-skill"
        ai = Ollama(settings)
        try:
            show(
                {
                    "매매방식": settings.trading_style,
                    "적용지침": {s: ai.profile_name(s) for s in ("swing", "day")}
                    if settings.trading_style == "both"
                    else ai.profile_name(),
                    "설치된원본": sorted(p.parent.name for p in root.glob("*/SKILL.md")),
                    "원본위치": str(root),
                    "원본도구자동실행": False,
                }
            )
        finally:
            ai.close()
        return 0
    if command == "configure":
        return configure(settings, console=arguments.console)
    if command == "doctor":
        return doctor(settings)
    if command == "accounts":
        settings.require_toss(account=False)
        api = Toss(settings)
        store = Store(settings.data_dir / "diagnostic")
        try:
            with store.exclusive():
                show(api.accounts())
        finally:
            api.close()
            store.close()
        return 0
    mode = getattr(arguments, "mode", "paper")
    if command in {"status", "dashboard"}:
        directory = ledger_directory(settings.data_dir, mode)
        target = directory / "portfolio.json"
        if command == "dashboard" and target.exists():
            snapshot = json.loads(target.read_text(encoding="utf-8"))
        else:
            with resources(replace(settings, trading_style="both"), mode, read_only=True) as (
                portfolio,
                _,
            ):
                if not isinstance(portfolio, Portfolio):
                    raise TradingError("통합 현황 연결을 준비하지 못했습니다.")
                snapshot = portfolio.snapshot()
        if command == "dashboard":
            page = directory / "portfolio.html"
            if not page.exists():
                page = write_dashboard(directory, snapshot)
            webbrowser.open(page.resolve().as_uri())
            show({"전략현황": str(page.resolve()), "주문": "실행하지 않음"})
        else:
            show(snapshot)
        return 0
    if command in {"history", "plans"}:
        store = Store(ledger_directory(settings.data_dir, mode))
        try:
            with store.exclusive():
                if settings.trading_style == "both":
                    children = {s: Store(store.root / "strategies" / s) for s in ("swing", "day")}
                    try:
                        show(
                            {s: c.history() for s, c in children.items()}
                            if command == "history"
                            else (children["day"].get("day_plans") or {})
                        )
                    finally:
                        for child in children.values():
                            child.close()
                else:
                    show(
                        store.history() if command == "history" else (store.get("day_plans") or {})
                    )
        finally:
            store.close()
        return 0
    with resources(
        settings, mode, demo=command == "demo", fixture_ai=getattr(arguments, "fixture_ai", False)
    ) as (trader, _):
        if command == "scan":
            candidates = trader.prepare()
            show({"후보수": len(candidates), "후보": [asdict(c) for c in candidates]})
        elif command in {"once", "demo"}:
            if isinstance(trader, Portfolio):
                reports = trader.cycle(force=True)
                show(
                    {
                        "모드": "합성 시세 모의 계좌" if command == "demo" else mode,
                        "매매방식": "both",
                        "전략": {s: asdict(r) for s, r in reports.items()},
                    }
                )
                return 2 if any(r.status == "blocked" for r in reports.values()) else 0
            report = trader.cycle()
            show(
                {
                    "모드": "합성 시세 모의 계좌" if command == "demo" else mode,
                    "매매방식": settings.trading_style,
                    **asdict(report),
                }
            )
            return 2 if report.status == "blocked" else 0
        elif command == "cancel":
            show({"취소접수": trader.cancel(arguments.order_id)})
        elif command == "resolve":
            trader.resolve(
                arguments.intent_id,
                order_id=arguments.order_id,
                not_submitted=arguments.not_submitted,
            )
            show({"해결": arguments.intent_id})
        elif command == "adopt":
            trader.adopt()
            show({"현재보유량": "새 기준으로 저장"})
        elif command == "run":
            print(
                f"{mode}/{settings.trading_style} 실행. 정규장 감지 후 점검합니다. Ctrl+C로 중지합니다.",
                flush=True,
            )
            run_lock = (
                trader.running()
                if isinstance(trader, Portfolio)
                else trader.store.exclusive("run.lock")
            )
            with run_lock:
                review_memory = DecisionMemory(settings.data_dir)
                if arguments.monitor:
                    try:
                        launch_monitor(settings.data_dir, mode)
                    except OSError:
                        logging.getLogger(__name__).warning(
                            "실시간 확인 창을 열지 못했습니다. 판단 실시간 보기.cmd로 다시 열 수 있습니다."
                        )
                if settings.trading_style == "swing":
                    try:
                        trader.prepare()
                    except TradingError as exc:
                        logging.getLogger(__name__).warning("후보 준비 보류: %s", exc)
                while True:
                    review_memory.cleanup_reviewed(now(), running=True)
                    started = time.monotonic()
                    if isinstance(trader, Portfolio):
                        reports = trader.cycle()
                        show({"전략": {s: asdict(r) for s, r in reports.items()}})
                        while time.monotonic() < started + 30:
                            time.sleep(min(5, max(0, started + 30 - time.monotonic())))
                        continue
                    report = trader.cycle()
                    show(asdict(report))
                    delay = (
                        settings.cycle_minutes * 60
                        if report.status in {"ok", "no_candidates", "no_day_setups"}
                        else 60
                    )
                    if report.status in {"day_exiting", "day_flat", "waiting_for_cancel"}:
                        delay = 30
                    deadline = started + delay
                    while time.monotonic() < deadline:
                        time.sleep(min(5, max(0, deadline - time.monotonic())))
    return 0


def main() -> int:
    try:
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        logging.getLogger("httpx").setLevel(logging.WARNING)
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8")
        arguments = parser().parse_args()
        return execute(arguments, Settings.load())
    except KeyboardInterrupt:
        print("새 판단과 새 주문 실행을 중지했습니다. 이미 접수된 주문은 토스에서 확인하세요.")
        return 130
    except TradingError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (ValueError, KeyError, TypeError, ArithmeticError, OSError, json.JSONDecodeError):
        print(
            "데이터·설정 또는 로컬 저장소 오류입니다. 새 주문을 중지하고 기록을 확인하세요.",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

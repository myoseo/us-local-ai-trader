from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from datetime import timedelta
from decimal import ROUND_DOWN, Decimal
from typing import Any

from .config import Settings
from .dashboard import write_dashboard
from .domain import (
    ACTIVE_ORDER_STATUSES,
    EASTERN,
    Account,
    Advisor,
    ApiError,
    Broker,
    Candidate,
    Clock,
    CycleReport,
    DataError,
    Market,
    NotSubmitted,
    OrderRequest,
    OrderState,
    Position,
    Quote,
    TradingError,
    number,
    timestamp,
)
from .engine import Trader
from .paper import PaperBroker
from .scanner import Scanner
from .store import FINAL_INTENT_STATUSES, Store, encode

STYLES = ("swing", "day")
ZERO = Decimal(0)


@dataclass
class Wallet:
    allocated: Decimal
    cash: Decimal
    reserved: Decimal = ZERO
    purchase_cost: Decimal = ZERO
    realized: Decimal = ZERO
    positions: dict[str, Position] = field(default_factory=dict)
    costs: dict[str, Decimal] = field(default_factory=dict)
    estimated_fees: bool = False
    available: Decimal = ZERO


class StrategyBroker:
    def __init__(self, portfolio: Portfolio, style: str) -> None:
        self.portfolio, self.style = portfolio, style
        self.identity = portfolio.broker.identity + ":strategy:" + style

    def account(self) -> Account:
        _, wallets = self.portfolio._synchronize()
        wallet = wallets[self.style]
        return Account(wallet.available, wallet.positions)

    def commission(self) -> Decimal:
        return self.portfolio.broker.commission()

    def open_orders(self) -> list[OrderState]:
        owned = {
            r["order_id"] for r in self.portfolio.stores[self.style].history() if r["order_id"]
        }
        return [o for o in self.portfolio.broker.open_orders() if o.order_id in owned]

    def sellable(self, symbol: str) -> Decimal:
        held = self.account().positions.get(symbol)
        return min(held.quantity if held else ZERO, self.portfolio.broker.sellable(symbol))

    def place(self, request: OrderRequest) -> str:
        try:
            self._preflight(request)
        except Exception as exc:
            message = (
                str(exc)
                if isinstance(exc, TradingError)
                else "주문 전 조회·검사를 완료하지 못했습니다."
            )
            raise NotSubmitted("주문은 전송하지 않았습니다. " + message) from exc
        return self.portfolio.broker.place(request)

    def _preflight(self, request: OrderRequest) -> None:
        if self.style == "swing":
            at = self.portfolio.clock()
            calendar = self.portfolio.market.calendar(at.astimezone(EASTERN).date())
            due = (self.portfolio.store.get("strategy_next_due") or {}).get("day")
            if (calendar.end and at >= calendar.end - timedelta(minutes=5)) or (
                due and at >= timestamp(due)
            ):
                raise ApiError(409, "day-check-priority")
        _, wallets = self.portfolio._synchronize(exclude_intent=request.client_id)
        wallet = wallets[self.style]
        if request.side == "BUY":
            cost = request.price * request.quantity * (1 + self.commission()) + Decimal("0.01")
            if cost > wallet.available:
                raise ApiError(422, "strategy-cash-exceeded")
        else:
            held = wallet.positions.get(request.symbol)
            if not held or request.quantity > min(
                held.quantity, self.portfolio.broker.sellable(request.symbol)
            ):
                raise ApiError(422, "strategy-shares-exceeded")
        if request.side == "BUY" and any(
            o.symbol == request.symbol for o in self.portfolio.broker.open_orders()
        ):
            raise ApiError(409, "opposite-pending-strategy-order")

    def order(self, order_id: str) -> OrderState:
        for style, store in self.portfolio.stores.items():
            if style != self.style and any(r["order_id"] == order_id for r in store.history()):
                raise DataError("다른 전략의 주문에 접근할 수 없습니다.")
        return self.portfolio.broker.order(order_id)

    def cancel(self, order_id: str) -> str:
        if order_id not in {r["order_id"] for r in self.portfolio.stores[self.style].history()}:
            raise DataError("해당 전략이 만든 주문만 취소할 수 있습니다.")
        return self.portfolio.broker.cancel(order_id)


class Portfolio:
    """한 증권 계좌의 자금·체결을 두 전략 장부에 대조하는 통합 실행 경계."""

    def __init__(
        self,
        market: Market,
        broker: Broker,
        advisors: dict[str, Advisor],
        store: Store,
        settings: Settings,
        clock: Clock,
    ) -> None:
        self.market, self.broker, self.store = market, broker, store
        self.settings, self.clock = settings, clock
        self._run_locked = False
        self.stores = {s: Store(store.root / "strategies" / s) for s in STYLES}
        self.traders: dict[str, Trader] = {}
        for style, child in self.stores.items():
            facade = StrategyBroker(self, style)
            child.bind(facade.identity)
            child.baseline({})
            self.traders[style] = Trader(
                market,
                facade,
                advisors[style],
                child,
                replace(settings, trading_style=style),
                clock,
                cache_store=store,
            )

    def close(self) -> None:
        for child in self.stores.values():
            child.close()

    @contextmanager
    def running(self) -> Iterator[None]:
        with self.store.exclusive("run.lock"):
            self._run_locked = True
            try:
                yield
            finally:
                self._run_locked = False

    def history(self) -> dict[str, list[dict[str, Any]]]:
        return {s: child.history() for s, child in self.stores.items()}

    def plans(self) -> dict[str, dict[str, Any]]:
        return self.traders["day"].plans()

    def prepare(self) -> list[Candidate]:
        with self.store.exclusive():
            actual, _ = self._synchronize()
            at = self.clock()
            calendar = self.market.calendar(at.astimezone(EASTERN).date())
            return Scanner(self.market, self.store, self.settings.candidate_count).prepare(
                calendar, at, set(actual.positions)
            )

    def cancel(self, order_id: str) -> str:
        with self.store.exclusive():
            for style, child in self.stores.items():
                if any(r["order_id"] == order_id for r in child.history()):
                    return self.traders[style].cancel(order_id)
            raise TradingError("통합 장부에서 해당 주문을 찾지 못했습니다.")

    def resolve(
        self, intent_id: str, *, order_id: str | None = None, not_submitted: bool = False
    ) -> None:
        with self.store.exclusive():
            for style, child in self.stores.items():
                if any(r["id"] == intent_id for r in child.history()):
                    self.traders[style].resolve(
                        intent_id, order_id=order_id, not_submitted=not_submitted
                    )
                    return
            raise TradingError("통합 장부에서 해당 주문 의도를 찾지 못했습니다.")

    def adopt(self) -> None:
        raise TradingError(
            "통합 장부의 수량 차이는 전략 소유권 확인이 필요합니다. 자동 adopt를 하지 않습니다."
        )

    def _wallet(self, style: str, funds: Decimal, exclude_intent: str | None) -> Wallet:
        wallet = Wallet(funds, funds)
        for row in self.stores[style].history():
            if row["id"] == exclude_intent:
                continue
            quantity = number(row["filled"])
            if quantity:
                if row["filled_amount"] is not None:
                    amount = number(row["filled_amount"])
                elif row["average"] is not None:
                    amount = quantity * number(row["average"])
                else:
                    raise DataError("체결 금액·평균가가 없어 전략 장부를 대조할 수 없습니다.")
                if amount <= 0:
                    raise DataError("체결 수량이 있지만 체결 금액이 유효하지 않습니다.")
                if row["commission"] is None:
                    if row["fee_rate"] is None:
                        raise DataError("체결 수수료와 적용 비율 기록이 없습니다.")
                    fee = amount * number(row["fee_rate"])
                    wallet.estimated_fees = True
                else:
                    fee = number(row["commission"])
                tax = number(row["tax"]) if row["tax"] is not None else ZERO
                wallet.estimated_fees |= row["tax"] is None
                symbol = row["symbol"]
                old = wallet.positions.get(symbol, Position(symbol, ZERO, ZERO))
                if row["side"] == "BUY":
                    cost = amount + fee + tax
                    total_cost = wallet.costs.get(symbol, ZERO) + cost
                    held = old.quantity + quantity
                    wallet.positions[symbol] = Position(symbol, held, total_cost / held)
                    wallet.costs[symbol] = total_cost
                    wallet.purchase_cost += cost
                    wallet.cash -= cost
                else:
                    if quantity > old.quantity:
                        raise DataError("전략 보유 수량보다 많은 매도 체결 기록입니다.")
                    sold_cost = wallet.costs[symbol] * quantity / old.quantity
                    proceeds = amount - fee - tax
                    wallet.cash += proceeds
                    wallet.realized += proceeds - sold_cost
                    left = old.quantity - quantity
                    if left:
                        wallet.costs[symbol] -= sold_cost
                        wallet.positions[symbol] = Position(
                            symbol, left, wallet.costs[symbol] / left
                        )
                    else:
                        wallet.positions.pop(symbol)
                        wallet.costs.pop(symbol)
            if row["status"] not in FINAL_INTENT_STATUSES and row["side"] == "BUY":
                remaining = number(row["quantity"]) - quantity
                rate = (
                    number(row["fee_rate"])
                    if row["fee_rate"] is not None
                    else self.broker.commission()
                )
                wallet.reserved += remaining * number(row["price"]) * (1 + rate) + Decimal("0.01")
        return wallet

    def _synchronize(
        self, *, exclude_intent: str | None = None
    ) -> tuple[Account, dict[str, Wallet]]:
        self.store.bind(self.broker.identity)
        funds = self.store.get("strategy_funding")
        if funds is None:
            lock = nullcontext() if self._run_locked else self.store.exclusive("run.lock")
            with lock:
                initial = self.broker.account()
                if (
                    initial.positions
                    or self.broker.open_orders()
                    or self.store.unresolved()
                    or any(c.history() for c in self.stores.values())
                    or any(r["status"] not in FINAL_INTENT_STATUSES for r in self.store.history())
                    or any(number(q) for q in (self.store.get("positions") or {}).values())
                ):
                    raise DataError(
                        "통합 장부는 보유·미체결·미확인 주문이 없는 계좌에서 시작하세요."
                    )
                # Keep a zero-cost ledger for each strategy. Cash belongs to the
                # account and is checked again before every order.
                funds = {s: "0" for s in STYLES}
                self.store.put_many({"strategy_funding": funds, "portfolio_mode": "combined_shared"})
        known: set[str] = set()
        for child in self.stores.values():
            for row in child.history():
                if row["id"] == exclude_intent:
                    continue
                if row["status"] in {"PREPARED", "UNKNOWN"}:
                    raise DataError(
                        "통합 장부에 미확인 주문이 있습니다. 해당 전략의 resolve로 먼저 확인하세요."
                    )
                if row["order_id"]:
                    known.add(row["order_id"])
                    incomplete = number(row["filled"]) > 0 and any(
                        row[k] is None for k in ("filled_amount", "commission", "tax")
                    )
                    if row["status"] not in FINAL_INTENT_STATUSES or incomplete:
                        state = self.broker.order(row["order_id"])
                        if not state.terminal and state.status not in ACTIVE_ORDER_STATUSES:
                            raise DataError(
                                "알 수 없는 주문 상태가 있어 두 전략의 새 매매를 보류합니다."
                            )
                        child.apply_order(row, state, self.clock())
            known.update(
                v for v in (child.get("day_cancel_requests") or {}).values() if v != "REQUESTING"
            )
        orders = self.broker.open_orders()
        if any(o.order_id not in known for o in orders):
            raise DataError("프로그램 밖의 미체결 주문이 있어 통합 매매를 보류합니다.")
        actual = self.broker.account()
        wallets = {s: self._wallet(s, number(funds[s]), exclude_intent) for s in STYLES}
        expected: dict[str, Decimal] = {}
        for style, wallet in wallets.items():
            if not self.stores[style].matches(wallet.positions):
                raise DataError("전략별 보유 기록이 체결 장부와 다릅니다.")
            for symbol, held in wallet.positions.items():
                expected[symbol] = expected.get(symbol, ZERO) + held.quantity
        if expected != {s: p.quantity for s, p in actual.positions.items() if p.quantity}:
            raise DataError(
                "실제 보유와 두 전략의 수량 합계가 다릅니다. 수동 거래·기업행사를 확인하세요."
            )
        # Existing 50:50 books retain their historical funding only for cost
        # accounting. Both strategies now see the same remaining account cash.
        if self.store.get("portfolio_mode") != "combined_shared":
            self.store.put("portfolio_mode", "combined_shared")
        reserved = sum((w.reserved for w in wallets.values()), ZERO)
        available = max(ZERO, actual.cash - reserved).quantize(
            Decimal("0.00000001"), rounding=ROUND_DOWN
        )
        for wallet in wallets.values():
            wallet.available = available
        return actual, wallets

    def cycle(self, *, force: bool = False) -> dict[str, CycleReport]:
        with self.store.exclusive():
            reports: dict[str, CycleReport] = {}
            try:
                self._synchronize()
                now = self.clock()
                calendar = self.market.calendar(now.astimezone(EASTERN).date())
                if not calendar.is_open(now, close_buffer=5):
                    reports = {s: CycleReport("market_closed") for s in STYLES}
                else:
                    due: dict[str, str] = self.store.get("strategy_next_due") or {}
                    for style in ("day", "swing"):
                        at = self.clock()
                        closing = bool(calendar.end and at >= calendar.end - timedelta(minutes=5))
                        if style == "swing" and closing:
                            reports[style] = CycleReport("paused_for_day_close")
                            continue
                        urgent = style == "day" and (
                            closing or bool(self.stores[style].get("day_pending_exits"))
                        )
                        if not force and not urgent and style in due and at < timestamp(due[style]):
                            reports[style] = CycleReport("waiting_for_next_check")
                            continue
                        if style == "swing" and reports["day"].status in {
                            "waiting_for_next_check",
                            "day_exiting",
                            "day_flat",
                            "waiting_for_cancel",
                        }:
                            reports[style] = CycleReport("waiting_for_day_check")
                            continue
                        analysis_deadline = at + timedelta(seconds=120)
                        if style == "swing":
                            analysis_deadline = at + timedelta(
                                seconds=self.settings.day_interval_minutes * 60 - 30
                            )
                            if "day" in due:
                                analysis_deadline = min(
                                    analysis_deadline,
                                    timestamp(due["day"]) - timedelta(seconds=30),
                                )
                            if calendar.end:
                                analysis_deadline = min(
                                    analysis_deadline, calendar.end - timedelta(minutes=5)
                                )
                            if analysis_deadline <= at:
                                reports[style] = CycleReport("waiting_for_next_check")
                                continue
                        report = self.traders[style].cycle(deadline=analysis_deadline)
                        reports[style] = report
                        delay = self.traders[style].settings.cycle_minutes * 60
                        if report.status in {"day_exiting", "day_flat", "waiting_for_cancel"}:
                            delay = 30
                        elif report.status == "blocked":
                            delay = 60
                        due[style] = (at + timedelta(seconds=delay)).isoformat()
                        self.store.put("strategy_next_due", due)
                    day_due = due.get("day")
                    overdue = day_due is not None and self.clock() >= timestamp(day_due)
                    closing_now = bool(
                        calendar.end and self.clock() >= calendar.end - timedelta(minutes=5)
                    )
                    if (overdue or closing_now) and reports["day"].status not in {
                        "day_exiting",
                        "day_flat",
                        "waiting_for_cancel",
                    }:
                        reports["day"] = self.traders["day"].cycle(
                            deadline=self.clock() + timedelta(seconds=120)
                        )
                        due["day"] = (
                            self.clock()
                            + timedelta(
                                seconds=30
                                if closing_now
                                else self.settings.day_interval_minutes * 60
                            )
                        ).isoformat()
                        self.store.put("strategy_next_due", due)
                self.store.put("combined_last_error", None)
                self.store.put(
                    "strategy_last_reports",
                    {s: {"status": r.status, "skipped": r.skipped} for s, r in reports.items()},
                )
                self._write_snapshot(*self._synchronize())
            except TradingError as exc:
                self.store.event("combined_blocked", message=str(exc))
                self.store.put("combined_last_error", str(exc))
                saved = self.store.get("portfolio_snapshot") or {}
                saved.setdefault(
                    "mode", "live" if self.broker.identity.startswith("toss:") else "paper"
                )
                saved["error"] = str(exc)
                saved["error_at"] = self.clock().isoformat()
                self._publish(saved)
                return {s: CycleReport("blocked", skipped=[str(exc)]) for s in STYLES}
            self.store.event(
                "combined_cycle",
                reports={
                    s: {"status": r.status, "submitted": r.submitted, "skipped": r.skipped}
                    for s, r in reports.items()
                },
            )
            return reports

    def snapshot(self) -> dict[str, Any]:
        with self.store.exclusive():
            return self._write_snapshot(*self._synchronize())

    def _write_snapshot(self, actual: Account, wallets: dict[str, Wallet]) -> dict[str, Any]:
        symbols = sorted({s for w in wallets.values() for s in w.positions})
        try:
            quotes = self.market.quotes(symbols) if symbols else {}
        except TradingError:
            quotes = {}
        strategies: dict[str, Any] = {}
        for style, wallet in wallets.items():
            positions = []
            unrealized: Decimal | None = ZERO
            for symbol, held in wallet.positions.items():
                quote: Quote | None = quotes.get(symbol)
                valid = (
                    quote is not None
                    and quote.currency == "USD"
                    and quote.price > 0
                    and quote.at is not None
                )
                value = quote.price * held.quantity if valid and quote else None
                pnl = value - wallet.costs[symbol] if value is not None else None
                unrealized = (
                    unrealized + pnl if unrealized is not None and pnl is not None else None
                )
                positions.append(
                    {
                        "symbol": symbol,
                        "quantity": str(held.quantity),
                        "average_cost": str(held.average),
                        "cost": str(wallet.costs[symbol]),
                        "price": str(quote.price) if valid and quote else None,
                        "price_at": quote.at.isoformat() if valid and quote and quote.at else None,
                        "market_value": str(value) if value is not None else None,
                        "unrealized_pnl": str(pnl) if pnl is not None else None,
                    }
                )
            profit = wallet.realized + unrealized if unrealized is not None else None
            strategies[style] = {
                "allocation_percent": None,
                "allocated_cash": None,
                "ledger_cash": None,
                "cash_scope": "shared",
                "available_cash": str(wallet.available),
                "reserved_cash": str(wallet.reserved),
                "purchase_cost": str(wallet.purchase_cost),
                "realized_pnl": str(wallet.realized),
                "unrealized_pnl": str(unrealized) if unrealized is not None else None,
                "total_pnl": str(profit) if profit is not None else None,
                "return_percent": str(profit / wallet.purchase_cost * 100)
                if profit is not None and wallet.purchase_cost
                else None,
                "fees_estimated": wallet.estimated_fees,
                "positions": positions,
            }
        result = {
            "updated_at": self.clock().isoformat(),
            "mode": "live" if self.broker.identity.startswith("toss:") else "paper",
            "reports": self.store.get("strategy_last_reports") or {},
            "account_available_cash": str(actual.cash),
            "unavailable_cash": str(
                max(ZERO, sum((w.reserved for w in wallets.values()), ZERO) - actual.cash)
            ),
            "return_basis": "누적 매수 원가 대비 실현·평가 손익 (수수료·세금 반영)",
            "unallocated_cash": "0",
            "shared_available_cash": str(wallets["day"].available),
            "shared_reserved_cash": str(sum((w.reserved for w in wallets.values()), ZERO)),
            "strategies": strategies,
        }
        if isinstance(self.broker, PaperBroker) and self.broker.cash_source is not None:
            result["toss_funding"] = self.broker.funding_snapshot()
        return self._publish(result)

    def _publish(self, result: dict[str, Any]) -> dict[str, Any]:
        self.store.put("portfolio_snapshot", result)
        target = self.store.root / "portfolio.json"
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(encode(result), encoding="utf-8")
        temporary.replace(target)
        try:
            write_dashboard(self.store.root, result)
        except OSError:
            logging.getLogger(__name__).warning(
                "현황 화면 저장을 다음 점검에 다시 시도합니다. 거래 장부는 저장됐습니다."
            )
        return result

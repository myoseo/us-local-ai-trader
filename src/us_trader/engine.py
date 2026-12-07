from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta
from decimal import ROUND_CEILING, ROUND_DOWN, Decimal
from typing import Any, Literal
from uuid import uuid4

from pydantic import ValidationError

from .config import Settings
from .day import DayRules
from .domain import (
    ACTIVE_ORDER_STATUSES,
    EASTERN,
    OPERATION_FAILURE_STATUSES,
    Account,
    Advisor,
    ApiError,
    Book,
    Broker,
    Calendar,
    Candidate,
    Clock,
    CycleReport,
    DataError,
    Market,
    NotSubmitted,
    OrderRequest,
    OrderState,
    OrderUncertain,
    Plan,
    Proposal,
    Quote,
    TradingError,
    number,
    timestamp,
)
from .ollama import Ollama
from .scanner import Scanner
from .store import FINAL_INTENT_STATUSES, Store


def order_price(raw: Decimal) -> Decimal:
    tick = Decimal("0.01") if raw >= 1 else Decimal("0.0001")
    return raw.quantize(tick, rounding=ROUND_DOWN)


def buy_quantity(budget: Decimal, price: Decimal, rate: Decimal) -> int:
    return int(max(Decimal(0), budget - Decimal("0.01")) / (price * (1 + rate)))


def minimum_fraction(amount: Decimal, total: Decimal) -> Decimal:
    return (amount / total).quantize(Decimal("0.00000001"), rounding=ROUND_CEILING)


class Trader:
    def __init__(
        self,
        market: Market,
        broker: Broker,
        advisor: Advisor,
        store: Store,
        settings: Settings,
        clock: Clock,
        *,
        cache_store: Store | None = None,
    ) -> None:
        self.market, self.broker, self.advisor = market, broker, advisor
        self.store, self.settings, self.clock = store, settings, clock
        self.scanner = Scanner(market, cache_store or store, settings.candidate_count)
        self.day = DayRules(market, store)
        if (
            isinstance(advisor, Ollama)
            and advisor.mode == "paper"
            and broker.identity.startswith("paper:toss:")
        ):
            advisor.paper_plan_facts = self._paper_plan_facts

    def _entry_price_limit(self, account: Account) -> Decimal | None:
        if not self.broker.identity.startswith("paper:toss:"):
            return None
        commission = number(self.broker.commission())
        return max(Decimal(0), account.cash - Decimal("0.01")) / (1 + commission)

    def _paper_plan_facts(
        self, candidates: list[Candidate]
    ) -> tuple[Account, dict[str, dict[str, Any]]]:
        symbols = [c.stock.symbol for c in candidates]
        quotes = self.market.quotes(symbols)
        books: dict[str, Book] = {}
        for symbol in symbols:
            try:
                books[symbol] = self.market.book(symbol)
            except ApiError as exc:
                if exc.status not in {400, 404, 422}:
                    raise
            except DataError:
                pass
        calendar = (
            self.market.calendar(self.clock().astimezone(EASTERN).date())
            if self.settings.trading_style == "day" else None
        )
        account = self.broker.account()
        at = self.clock()
        rate = number(self.broker.commission())
        result = {}
        for candidate in candidates:
            symbol = candidate.stock.symbol
            quote, book = quotes.get(symbol), books.get(symbol)
            ask = None
            if quote and book:
                try:
                    self._check_quote(quote, book, at)
                    ask = order_price(book.ask)
                except DataError:
                    pass
            held = account.positions.get(symbol)
            # The paper broker fills immediately, so its strategy position is fully sellable.
            sellable = int(held.quantity) if held else 0
            maximum = (
                buy_quantity(account.cash, ask, rate) if ask and candidate.stock.eligible else 0
            )
            facts: dict[str, Any] = {
                "current_price": quote.price if quote and ask else None,
                "current_at": quote.at if quote and ask else None,
                "order_capacity": {
                    "checked_at": at,
                    "ask": ask,
                    "max_buy_shares": maximum,
                    "min_buy_fraction": minimum_fraction(
                        ask * (1 + rate) + Decimal("0.01"), account.cash
                    ) if maximum and ask else None,
                    "sellable_shares": sellable,
                    "min_sell_fraction": minimum_fraction(Decimal(1), held.quantity)
                    if sellable and held and ask else None,
                },
            }
            if calendar is not None:
                facts["entry_signal_check"] = self.day.signal_check(
                    candidate, facts["current_price"], ask, calendar, at
                )
            result[symbol] = facts
        return account, result

    def history(self) -> list[dict[str, Any]]:
        return self.store.history()

    def plans(self) -> dict[str, dict[str, Any]]:
        return self.day.plans()

    def prepare(self) -> list[Candidate]:
        with self.store.exclusive():
            self.store.bind(self.broker.identity)
            account = self.broker.account()
            now = self.clock()
            calendar = self.market.calendar(now.astimezone(EASTERN).date())
            return self.scanner.prepare(
                calendar, now, set(account.positions), self._entry_price_limit(account)
            )

    def synchronize(self) -> Account:
        self.store.bind(self.broker.identity)
        if self.store.get("portfolio_mode") in {"combined", "combined_shared"}:
            raise DataError("이 계좌는 통합 운영 장부를 사용합니다. --style both로 실행하세요.")
        self.store.baseline(self.broker.account().positions)
        if self.store.unresolved():
            raise TradingError(
                "미확인 주문이 있습니다. history와 토스 주문 내역을 대조해 resolve 하세요."
            )
        for intent in self.store.history():
            if intent["order_id"] and intent["status"] not in FINAL_INTENT_STATUSES:
                state = self.broker.order(intent["order_id"])
                if not state.terminal and state.status not in ACTIVE_ORDER_STATUSES:
                    raise DataError("알 수 없는 증권사 주문 상태입니다. 새 주문을 보류합니다.")
                self.store.apply_order(intent, state, self.clock())
        account = self.broker.account()
        if not self.store.matches(account.positions):
            raise DataError(
                "보유 수량이 주문 기록과 다릅니다. 수동 거래·기업행사를 확인한 뒤 adopt 하세요."
            )
        known = {row["order_id"] for row in self.store.history() if row["order_id"]}
        known.update(
            value
            for value in (self.store.get("day_cancel_requests") or {}).values()
            if value != "REQUESTING"
        )
        if any(o.order_id not in known for o in self.broker.open_orders()):
            raise DataError("프로그램 밖의 미체결 주문이 있습니다. 토스에서 먼저 확인하세요.")
        previous_style = self.store.get("trading_style")
        if previous_style is None and self.store.history():
            previous_style = "swing"
        if previous_style and previous_style != self.settings.trading_style:
            if account.positions or self.broker.open_orders() or self.store.unresolved():
                raise DataError("보유·미체결 주문이 있어 스윙/단타 방식을 바꿀 수 없습니다.")
        self.store.put("trading_style", self.settings.trading_style)
        return account

    def cycle(self, *, deadline: datetime | None = None) -> CycleReport:
        with self.store.exclusive():
            try:
                report = self._cycle(deadline=deadline)
            except (TradingError, ValidationError) as exc:
                message = (
                    str(exc) if isinstance(exc, TradingError) else "AI 제안 형식이 잘못되었습니다."
                )
                self.store.event("blocked", message=message)
                report = CycleReport("blocked", skipped=[message])
            finally:
                self.store.export()
            self.store.event(
                "cycle", status=report.status, submitted=report.submitted, skipped=report.skipped
            )
            return report

    def _cycle(self, *, deadline: datetime | None = None) -> CycleReport:
        account = self.synchronize()
        now = self.clock()
        calendar = self.market.calendar(now.astimezone(EASTERN).date())
        is_day = self.settings.trading_style == "day"
        if not calendar.is_open(now, close_buffer=5 if is_day else 60):
            return CycleReport("market_closed")
        if self.settings.trading_style == "day":
            exit_report = self._day_exit(account, calendar, now)
            if exit_report is not None:
                return exit_report
            if (
                calendar.end
                and now >= calendar.end - timedelta(minutes=30)
                and not account.positions
            ):
                return CycleReport("day_entry_window_closed")
        if (
            self.settings.trading_style == "day"
            and calendar.start
            and now < calendar.start + timedelta(minutes=20)
            and not account.positions
        ):
            return CycleReport("waiting_for_opening_range")
        candidates = self.scanner.prepare(
            calendar, now, set(account.positions), self._entry_price_limit(account)
        )
        if not candidates:
            return CycleReport("no_candidates")
        if self.settings.trading_style == "day":
            candidates = self.day.enrich(candidates, account, calendar, self.clock())
            if not candidates:
                return CycleReport("no_day_setups")
        current = self.market.quotes([c.stock.symbol for c in candidates])
        refreshed: list[Candidate] = []
        invalid_price = False
        for candidate in candidates:
            quote = current.get(candidate.stock.symbol)
            try:
                self._check_price(quote, self.clock())
            except DataError:
                if candidate.stock.symbol in account.positions:
                    raise
                invalid_price = True
                continue
            if quote is not None:
                if (
                    self.broker.identity.startswith("paper:toss:")
                    and candidate.stock.symbol not in account.positions
                    and buy_quantity(
                        account.cash, quote.price, number(self.broker.commission())
                    ) == 0
                ):
                    continue
                refreshed.append(replace(candidate, current_price=quote.price, current_at=quote.at))
        candidates = refreshed
        if not candidates:
            if invalid_price:
                raise DataError("최신 시세가 확인된 후보가 없습니다.")
            return CycleReport("no_candidates")
        try:
            if is_day:
                exit_report = self._day_followup()
                if exit_report is not None:
                    return exit_report
                budget = min(240, max(5, self.settings.cycle_minutes * 60 - 30))
                analysis_deadline = self.clock() + timedelta(seconds=budget)
                if deadline is not None:
                    analysis_deadline = min(analysis_deadline, deadline)
                if calendar.end:
                    analysis_deadline = min(analysis_deadline, calendar.end - timedelta(minutes=5))
                plan = self.advisor.propose(candidates, account, deadline=analysis_deadline)
            elif deadline is not None:
                plan = self.advisor.propose(candidates, account, deadline=deadline)
            else:
                plan = self.advisor.propose(candidates, account)
        except (TradingError, ValidationError):
            if is_day:
                exit_report = self._day_followup()
                if exit_report is not None:
                    return exit_report
            raise
        if is_day:
            exit_report = self._day_followup()
            if exit_report is not None:
                return exit_report
        return self._execute_plan(plan, account, candidates, calendar)

    def _day_followup(self) -> CycleReport | None:
        account = self.synchronize()
        now = self.clock()
        calendar = self.market.calendar(now.astimezone(EASTERN).date())
        if not calendar.is_open(now, close_buffer=5):
            return CycleReport("market_closed")
        return self._day_exit(account, calendar, now)

    def _execute_plan(
        self,
        plan: Plan,
        account: Account,
        candidates: list[Candidate],
        calendar: Calendar,
        *,
        forced: bool = False,
    ) -> CycleReport:
        now = self.clock()
        allowed = {c.stock.symbol for c in candidates}
        if forced:
            allowed = set(account.positions)
        symbols = [p.symbol for p in plan.proposals]
        if len(symbols) != len(set(symbols)) or not set(symbols) <= allowed:
            raise DataError("AI 제안에 중복 또는 허용 목록 밖 종목이 있습니다.")
        total = sum(
            (Decimal(str(p.fraction)) for p in plan.proposals if p.action == "buy"), Decimal(0)
        )
        if total > 1:
            raise DataError("AI 매수 비중 합계가 가용 현금의 100%를 넘습니다.")
        self.store.event("plan", plan=plan.model_dump(mode="json"))
        report = CycleReport("day_exiting" if forced else "ok")
        budget_base = plan._cash_basis if plan._cash_basis is not None else account.cash
        remaining = budget_base
        bucket = int(now.timestamp()) // (self.settings.cycle_minutes * 60)
        cycle_id = f"{calendar.day}:{bucket}"
        if self.settings.trading_style == "day":
            cycle_id = f"{calendar.day}:day:{bucket}"
        if forced:
            cycle_id = f"{calendar.day}:day-exit:{int(now.timestamp()) // 30}"
        for proposal in sorted(plan.proposals, key=lambda p: p.action != "sell"):
            side: Literal["BUY", "SELL"]
            if proposal.action == "hold" or proposal.fraction == 0:
                continue
            fresh = self.synchronize()
            now = self.clock()
            current_calendar = self.market.calendar(now.astimezone(EASTERN).date())
            if not current_calendar.is_open(now, close_buffer=5 if forced else 60):
                report.skipped.append("정규장 종료 또는 마감 직전: 남은 주문 보류")
                break
            stock = self.market.stock(proposal.symbol)
            if not stock.eligible and proposal.action == "buy":
                report.skipped.append(f"{proposal.symbol}: 거래 대상에서 제외됨")
                continue
            if proposal.symbol in {o.symbol for o in self.broker.open_orders()}:
                report.skipped.append(f"{proposal.symbol}: 미체결 주문 존재")
                continue
            quote = self.market.quotes([proposal.symbol]).get(proposal.symbol)
            book = self.market.book(proposal.symbol)
            self._check_quote(quote, book, self.clock())
            raw_price = book.ask if proposal.action == "buy" else book.bid
            price = order_price(raw_price)
            if price <= 0:
                raise DataError("유효한 지정가를 만들 수 없습니다.")
            fraction = Decimal(str(proposal.fraction))
            rate = number(self.broker.commission())
            if rate > 1:
                raise DataError("수수료율을 확인할 수 없습니다.")
            if proposal.action == "buy":
                budget = min(budget_base * fraction, fresh.cash, remaining)
                quantity = buy_quantity(budget, price, rate)
                side = "BUY"
            else:
                held = fresh.positions.get(proposal.symbol)
                available = self.broker.sellable(proposal.symbol)
                quantity = int(min(held.quantity * fraction if held else Decimal(0), available))
                side = "SELL"
            if quantity < 1:
                report.skipped.append(f"{proposal.symbol}: 주문할 정수 수량 부족")
                continue
            at_submit = self.clock()
            if not current_calendar.is_open(at_submit, close_buffer=5 if forced else 60):
                report.skipped.append("정규장 종료: 주문 보류")
                break
            self._check_quote(quote, book, at_submit)
            day_plan: dict[str, Any] | None = None
            if self.settings.trading_style == "day" and side == "BUY":
                candidate = next(c for c in candidates if c.stock.symbol == proposal.symbol)
                if (self.broker.identity.startswith("paper:toss:") and candidate.intraday
                        and quote and quote.price <= candidate.intraday.opening_high):
                    report.skipped.append(f"{proposal.symbol}: 현재가가 개장범위 고점을 넘지 못했습니다.")
                    continue
                try:
                    day_plan = self.day.entry_plan(candidate, price, current_calendar, at_submit)
                except DataError as exc:
                    report.skipped.append(f"{proposal.symbol}: {exc}")
                    continue
            request = OrderRequest(uuid4().hex, proposal.symbol, side, quantity, price)
            if not self.store.prepare(cycle_id, request, at_submit, fee_rate=rate):
                report.skipped.append(f"{proposal.symbol}: 이 점검 주기에서 이미 처리한 주문")
                continue
            if day_plan is not None:
                self.day.remember(proposal.symbol, day_plan, request.client_id)
            try:
                order_id = self.broker.place(request)
            except NotSubmitted:
                self.store.mark(request.client_id, "NOT_SUBMITTED", self.clock())
                raise
            except ApiError as exc:
                rejected = 400 <= exc.status < 500 and exc.status != 408
                self.store.mark(
                    request.client_id, "REJECTED" if rejected else "UNKNOWN", self.clock()
                )
                raise
            except Exception as exc:
                self.store.mark(request.client_id, "UNKNOWN", self.clock())
                raise OrderUncertain(
                    "주문 제출 결과가 불명확합니다. 자동 재전송을 중지합니다."
                ) from exc
            self.store.mark(request.client_id, "SUBMITTED", self.clock(), order_id)
            report.submitted.append(order_id)
            if side == "BUY":
                remaining -= price * quantity * (1 + rate) + Decimal("0.01")
            self.synchronize()
        return report

    def _day_exit(self, account: Account, calendar: Calendar, now: datetime) -> CycleReport | None:
        closing = bool(calendar.end and now >= calendar.end - timedelta(minutes=5))
        pending: dict[str, str] = self.store.get("day_pending_exits") or {}
        if not closing:
            quotes = self.market.quotes(list(account.positions)) if account.positions else {}
            for symbol in account.positions:
                self._check_price(quotes.get(symbol), now)
            pending.update(self.day.exits(account, quotes, calendar, now))
        if not closing and not pending:
            return None
        self.store.put("day_pending_exits", pending)
        known = {r["order_id"] for r in self.history() if r["order_id"]}
        for order in self.broker.open_orders():
            if order.order_id in known and (closing or order.symbol in pending):
                if self._cancel_retry_ready(order):
                    self._request_cancel(order.order_id)
        fresh = self.synchronize()
        if any(closing or o.symbol in pending for o in self.broker.open_orders()):
            return CycleReport("waiting_for_cancel")
        quotes = self.market.quotes(list(fresh.positions)) if fresh.positions else {}
        for symbol in fresh.positions:
            self._check_price(quotes.get(symbol), self.clock())
        pending.update(self.day.exits(fresh, quotes, calendar, self.clock()))
        pending = {s: reason for s, reason in pending.items() if s in fresh.positions}
        self.store.put("day_pending_exits", pending)
        if not pending:
            return CycleReport("day_flat") if closing else None
        plan = Plan(
            proposals=[
                Proposal(symbol=s, action="sell", fraction=1, reason=reason)
                for s, reason in pending.items()
            ]
        )
        return self._execute_plan(plan, fresh, [], calendar, forced=True)

    def _cancel_retry_ready(self, order: OrderState) -> bool:
        operations: dict[str, str] = self.store.get("day_cancel_requests") or {}
        operation_id = operations.get(order.order_id)
        if operation_id is None:
            return True
        dates: dict[str, str] = self.store.get("cancel_requested_at") or {}
        recorded = dates.get(order.order_id)
        old = recorded is None or (self.clock() - timestamp(recorded)).total_seconds() >= 60
        if operation_id == "REQUESTING":
            return old and order.status in {"PENDING", "PARTIAL_FILLED"}
        try:
            operation = self.broker.order(operation_id)
        except ApiError as exc:
            if exc.status == 404:
                return old and order.status in {"PENDING", "PARTIAL_FILLED"}
            raise
        return operation.status in OPERATION_FAILURE_STATUSES | {"REJECTED"}

    def _request_cancel(self, order_id: str) -> str:
        operations: dict[str, str] = self.store.get("day_cancel_requests") or {}
        dates: dict[str, str] = self.store.get("cancel_requested_at") or {}
        operations[order_id] = "REQUESTING"
        dates[order_id] = self.clock().isoformat()
        self.store.put("day_cancel_requests", operations)
        self.store.put("cancel_requested_at", dates)
        try:
            operation_id = self.broker.cancel(order_id)
        except ApiError as exc:
            if 400 <= exc.status < 500 and exc.status != 408:
                operations.pop(order_id, None)
                dates.pop(order_id, None)
                self.store.put("day_cancel_requests", operations)
                self.store.put("cancel_requested_at", dates)
            raise
        operations[order_id] = operation_id
        self.store.put("day_cancel_requests", operations)
        self.store.event("cancel_requested", order_id=order_id, operation_id=operation_id)
        return operation_id

    def resolve(
        self, intent_id: str, *, order_id: str | None = None, not_submitted: bool = False
    ) -> None:
        with self.store.exclusive():
            self.store.bind(self.broker.identity)
            intent = next((r for r in self.history() if r["id"] == intent_id), None)
            if intent is None or intent["status"] not in {"UNKNOWN", "PREPARED"}:
                raise TradingError("해결할 미확인 주문 의도를 찾지 못했습니다.")
            if bool(order_id) == not_submitted:
                raise TradingError("실제 order-id 또는 not-submitted 중 하나를 지정하세요.")
            if order_id:
                if any(r["order_id"] == order_id for r in self.history()):
                    raise TradingError("이미 다른 의도에 연결된 주문입니다.")
                state = self.broker.order(order_id)
                if (
                    state.symbol != intent["symbol"]
                    or state.side != intent["side"]
                    or state.quantity != Decimal(intent["quantity"])
                    or state.price != Decimal(intent["price"])
                    or state.at < timestamp(intent["created_at"]) - timedelta(minutes=1)
                    or state.at > self.clock() + timedelta(minutes=1)
                ):
                    raise TradingError(
                        "지정한 실제 주문이 의도의 종목·방향·수량·가격·시각과 다릅니다."
                    )
                self.store.mark(intent_id, "SUBMITTED", self.clock(), order_id)
                self.synchronize()
            else:
                self.store.mark(intent_id, "NOT_SUBMITTED", self.clock())
            self.store.event(
                "operator_resolve",
                intent_id=intent_id,
                order_id=order_id,
                not_submitted=not_submitted,
            )
            self.store.export()

    def adopt(self) -> None:
        with self.store.exclusive():
            self.store.bind(self.broker.identity)
            if self.store.unresolved():
                raise TradingError("미확인 주문부터 resolve 하세요.")
            for intent in self.history():
                if intent["order_id"] and intent["status"] not in FINAL_INTENT_STATUSES:
                    self.store.apply_order(
                        intent, self.broker.order(intent["order_id"]), self.clock()
                    )
            self.store.baseline(self.broker.account().positions, adopt=True)
            self.store.event("operator_adopt")
            self.store.export()

    def cancel(self, order_id: str) -> str:
        with self.store.exclusive():
            self.store.bind(self.broker.identity)
            if order_id not in {r["order_id"] for r in self.history()}:
                raise TradingError("프로그램이 관리하는 주문만 취소할 수 있습니다.")
            if self.broker.order(order_id).terminal:
                raise TradingError("이미 종료된 주문입니다.")
            operation_id = self._request_cancel(order_id)
            self.synchronize()
            self.store.export()
            return operation_id

    def _check_time(self, at: datetime | None, now: datetime) -> None:
        if at is None or at.tzinfo is None:
            raise DataError("시세 기준시각이 없어 주문을 보류합니다.")
        age = (now - at).total_seconds()
        if age < -2 or age > self.settings.quote_max_age:
            raise DataError("시세가 오래되었거나 기준시각이 미래입니다.")

    def _check_price(self, quote: Quote | None, now: datetime) -> None:
        if quote is None or quote.currency != "USD" or number(quote.price) <= 0:
            raise DataError("달러 기준 현재가가 없습니다.")
        self._check_time(quote.at, now)

    def _check_quote(self, quote: Quote | None, book: Book, now: datetime) -> None:
        self._check_price(quote, now)
        self._check_time(book.at, now)
        if book.currency != "USD" or number(book.bid) <= 0 or number(book.ask) <= 0:
            raise DataError("가격이 유효하지 않습니다.")
        if book.bid > book.ask:
            raise DataError("매수·매도 호가 순서가 올바르지 않습니다.")

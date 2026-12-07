from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Any
from uuid import uuid4

from .domain import (
    EASTERN,
    Account,
    Bar,
    Book,
    Calendar,
    Candle,
    Clock,
    NotSubmitted,
    OrderRequest,
    OrderState,
    Position,
    Quote,
    Stock,
    TradingError,
    number,
    timestamp,
)
from .store import Store


class PaperBroker:
    identity = "paper"

    def __init__(
        self,
        store: Store,
        clock: Clock,
        *,
        cash: Decimal = Decimal(10000),
        rate: Decimal = Decimal("0.001"),
        cash_source: Callable[[], Decimal] | None = None,
        identity: str = "paper",
    ) -> None:
        self.store, self.clock, self.rate = store, clock, rate
        self.identity, self.cash_source = identity, cash_source
        self._funds_at: datetime | None = None
        self._funds = Decimal(0)
        with store.exclusive():
            saved = store.get("paper")
            if saved is not None:
                if saved.get("funding_source", "paper") != identity:
                    raise TradingError("모의 장부와 조회 계좌가 다릅니다.")
            else:
                state: dict[str, Any] = {"positions": {}, "orders": {}}
                if cash_source is None:
                    state["cash"] = str(cash)
                else:
                    state.update(funding_source=identity, paper_cash_flow="0")
                store.put("paper", state)

    def _live_funds(self) -> Decimal:
        assert self.cash_source is not None
        now = self.clock()
        if self._funds_at is None or not 0 <= (now - self._funds_at).total_seconds() < 30:
            self._funds = number(self.cash_source())
            self._funds_at = self.clock()
        return self._funds

    def _state(self) -> dict[str, Any]:
        result: dict[str, Any] = self.store.get("paper")
        return result

    def funding_snapshot(self) -> dict[str, str] | None:
        if self._funds_at is None:
            return None
        return {
            "cash_buying_power": str(self._funds),
            "as_of": self._funds_at.isoformat(),
            "opening_cash": self._state()["opening_cash"],
        }

    def account(self) -> Account:
        data = self._state()
        if self.cash_source is None:
            cash = number(data["cash"])
        else:
            funds = self._live_funds()
            if "opening_cash" not in data:
                data.update(opening_cash=str(funds), opened_at=self.clock().isoformat())
                self.store.put("paper", data)
            cash = max(Decimal(0), min(funds, funds + Decimal(data["paper_cash_flow"])))
        return Account(
            cash,
            {
                s: Position(s, number(p["quantity"]), number(p["average"]))
                for s, p in data["positions"].items()
                if number(p["quantity"])
            },
        )

    def open_orders(self) -> list[OrderState]:
        return []

    def commission(self) -> Decimal:
        return self.rate

    def sellable(self, symbol: str) -> Decimal:
        position = self.account().positions.get(symbol)
        return position.quantity if position else Decimal(0)

    def place(self, order: OrderRequest) -> str:
        try:
            account = self.account()
        except TradingError as exc:
            raise NotSubmitted("모의 주문 전 잔고 조회 실패: " + str(exc)) from exc
        if order.quantity < 1 or order.price <= 0:
            raise TradingError("모의 주문 수량·가격이 올바르지 않습니다.")
        quantity = Decimal(order.quantity)
        amount = order.price * quantity
        position = account.positions.get(
            order.symbol, Position(order.symbol, Decimal(0), order.price)
        )
        data = self._state()
        if order.side == "BUY":
            total = amount * (1 + self.rate)
            if total > account.cash:
                raise NotSubmitted("모의 계좌 현금이 부족합니다.")
            cash_change = -total
            new_quantity = position.quantity + quantity
            average = (position.average * position.quantity + amount) / new_quantity
        else:
            if quantity > position.quantity:
                raise NotSubmitted("모의 계좌 보유 수량이 부족합니다.")
            cash_change = amount * (1 - self.rate)
            new_quantity, average = position.quantity - quantity, position.average
        if self.cash_source is None:
            data["cash"] = str(account.cash + cash_change)
        else:
            # Preserve all fills even while a withdrawal limits the next available budget.
            data["paper_cash_flow"] = str(Decimal(data["paper_cash_flow"]) + cash_change)
        if new_quantity:
            data["positions"][order.symbol] = {
                "quantity": str(new_quantity),
                "average": str(average),
            }
        else:
            data["positions"].pop(order.symbol, None)
        order_id = "paper-" + uuid4().hex
        data["orders"][order_id] = {
            "symbol": order.symbol,
            "side": order.side,
            "quantity": str(quantity),
            "price": str(order.price),
            "at": self.clock().isoformat(),
        }
        self.store.put("paper", data)
        return order_id

    def order(self, order_id: str) -> OrderState:
        row = self._state()["orders"][order_id]
        return OrderState(
            order_id,
            row["symbol"],
            row["side"],
            number(row["quantity"]),
            number(row["price"]),
            "FILLED",
            number(row["quantity"]),
            number(row["price"]),
            timestamp(row["at"]),
            number(row["price"]) * number(row["quantity"]),
            number(row["price"]) * number(row["quantity"]) * self.rate,
            Decimal(0),
        )

    def cancel(self, order_id: str) -> str:
        raise TradingError("모의 주문은 즉시 체결되므로 취소할 미체결 주문이 없습니다.")


class DemoMarket:
    """실제 시세가 아닌 재현 가능한 합성 데이터."""

    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self.reference = clock().replace(second=0, microsecond=0)

    def calendar(self, day: date) -> Calendar:
        previous = day - timedelta(days=1)
        while previous.weekday() >= 5:
            previous -= timedelta(days=1)
        return Calendar(
            day,
            previous,
            self.reference - timedelta(minutes=20),
            self.reference + timedelta(minutes=370),
        )

    def universe(self) -> list[Stock]:
        return [self.stock("DEMOA"), self.stock("DEMOB")]

    def stock(self, symbol: str) -> Stock:
        return Stock(symbol, "합성 시세 " + symbol, "NASDAQ", symbol in {"DEMOA", "DEMOB"})

    def candles(self, symbol: str) -> list[Candle]:
        today = self.clock().astimezone(EASTERN).date()
        day = today - timedelta(days=1)
        result: list[Candle] = []
        while len(result) < 100:
            if day.weekday() < 5:
                index = len(result)
                base = Decimal(100) if symbol == "DEMOA" else Decimal(50)
                close = base - Decimal(index) / (10 if symbol == "DEMOA" else -20)
                result.append(Candle(day, close, Decimal(1000000 if symbol == "DEMOA" else 700000)))
            day -= timedelta(days=1)
        return result

    def quotes(self, symbols: list[str]) -> dict[str, Quote]:
        return {
            s: Quote(s, Decimal(100) if s == "DEMOA" else Decimal(50), self.clock())
            for s in symbols
        }

    def minutes(self, symbol: str, start: datetime, end: datetime) -> list[Bar]:
        result: list[Bar] = []
        count = int((end - start).total_seconds() // 60)
        base = Decimal(100) if symbol == "DEMOA" else Decimal(50)
        for i in range(1, min(count, 390) + 1):
            price = base - Decimal("0.2") if i <= 15 else base
            result.append(
                Bar(
                    start + timedelta(minutes=i),
                    price,
                    price + Decimal("0.01"),
                    price - Decimal("0.01"),
                    price,
                    Decimal(10000),
                )
            )
        return result

    def book(self, symbol: str) -> Book:
        price = Decimal(100) if symbol == "DEMOA" else Decimal(50)
        return Book(price - Decimal("0.01"), price + Decimal("0.01"), self.clock())

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal as D

from us_trader.config import Settings
from us_trader.domain import (
    Account,
    ApiError,
    Book,
    Calendar,
    Candidate,
    Candle,
    OrderRequest,
    OrderState,
    OrderUncertain,
    Plan,
    Position,
    Quote,
    Stock,
)
from us_trader.engine import Trader
from us_trader.store import Store

NOW = datetime(2026, 10, 29, 15, tzinfo=UTC)


class MarketFixture:
    def calendar(self, day: date) -> Calendar:
        return Calendar(
            day, date(2026, 10, 28), NOW.replace(hour=13, minute=30), NOW.replace(hour=20)
        )

    def universe(self) -> list[Stock]:
        return [Stock("ACME", "테스트 주식", "NASDAQ", True)]

    def stock(self, symbol: str) -> Stock:
        return Stock(symbol, "테스트 주식", "NASDAQ", True)

    def candles(self, symbol: str) -> list[Candle]:
        return [
            Candle(date(2026, 10, 28) - timedelta(days=i), D(100) - D(i) / 10, D(1000000))
            for i in range(100)
        ]

    def quotes(self, symbols: list[str]) -> dict[str, Quote]:
        return {s: Quote(s, D("99.99"), NOW) for s in symbols}

    def book(self, symbol: str) -> Book:
        return Book(D("99.98"), D("100"), NOW)


class BrokerFixture:
    identity = "test:1"

    def __init__(self) -> None:
        self.cash = D(1000)
        self.positions: dict[str, Position] = {}
        self.orders: dict[str, OrderState] = {}
        self.calls: list[OrderRequest] = []

    def account(self) -> Account:
        return Account(self.cash, {s: p for s, p in self.positions.items() if p.quantity})

    def open_orders(self) -> list[OrderState]:
        return [o for o in self.orders.values() if not o.terminal]

    def commission(self) -> D:
        return D("0.001")

    def sellable(self, symbol: str) -> D:
        return self.positions[symbol].quantity if symbol in self.positions else D(0)

    def place(self, order: OrderRequest) -> str:
        self.calls.append(order)
        oid = str(len(self.calls))
        quantity = D(order.quantity)
        old = self.positions.get(order.symbol, Position(order.symbol, D(0), order.price))
        if order.side == "BUY":
            self.cash -= quantity * order.price * D("1.001")
            self.positions[order.symbol] = Position(
                order.symbol, old.quantity + quantity, order.price
            )
        else:
            self.cash += quantity * order.price * D("0.999")
            self.positions[order.symbol] = Position(
                order.symbol, old.quantity - quantity, old.average
            )
        self.orders[oid] = OrderState(
            oid,
            order.symbol,
            order.side,
            quantity,
            order.price,
            "FILLED",
            quantity,
            order.price,
            NOW,
            order.price * quantity,
            order.price * quantity * D("0.001"),
            D(0),
        )
        return oid

    def order(self, order_id: str) -> OrderState:
        try:
            return self.orders[order_id]
        except KeyError as exc:
            raise ApiError(404, "order-not-found") from exc

    def cancel(self, order_id: str) -> str:
        raise AssertionError("이 시나리오에서는 취소하지 않음")


class AdvisorFixture:
    def __init__(self, plan: dict | None = None) -> None:
        self.calls = 0
        self.plan = plan or {
            "proposals": [
                {"symbol": "ACME", "action": "buy", "fraction": 1, "reason": "입력 시세 비교"}
            ]
        }

    def propose(self, candidates: list[Candidate], account: Account, *, deadline=None) -> Plan:
        self.calls += 1
        return Plan.model_validate(self.plan)


def make_trader(tmp_path, *, now=NOW, broker=None, market=None, advisor=None):
    broker = broker or BrokerFixture()
    market = market or MarketFixture()
    advisor = advisor or AdvisorFixture()
    trader = Trader(
        market, broker, advisor, Store(tmp_path), Settings(data_dir=tmp_path), lambda: now
    )
    return trader, broker, advisor


def test_closed_market_never_calls_ai_or_submits(tmp_path) -> None:
    trader, broker, advisor = make_trader(tmp_path, now=NOW.replace(hour=12))
    report = trader.cycle()
    assert report.status == "market_closed"
    assert broker.calls == []
    assert advisor.calls == 0


def test_whole_cash_plan_keeps_fees_inside_cash_and_tracks_fill(tmp_path) -> None:
    trader, broker, _ = make_trader(tmp_path)
    report = trader.cycle()
    assert report.status == "ok"
    assert len(broker.calls) == 1
    assert broker.calls[0].quantity == 9
    assert broker.cash == D("99.100")
    assert trader.history()[0]["filled"] == "9"


def test_ambiguous_submission_survives_restart_and_is_never_resent(tmp_path) -> None:
    class LostReply(BrokerFixture):
        def place(self, order: OrderRequest) -> str:
            super().place(order)
            raise OrderUncertain("전송 결과를 알 수 없음")

    broker = LostReply()
    trader, _, _ = make_trader(tmp_path, broker=broker)
    assert trader.cycle().status == "blocked"
    assert trader.history()[0]["status"] == "UNKNOWN"
    restarted, _, _ = make_trader(tmp_path, broker=broker, now=NOW + timedelta(minutes=40))
    assert restarted.cycle().status == "blocked"
    assert len(broker.calls) == 1


def test_operator_can_bind_uncertain_intent_to_confirmed_broker_order(tmp_path) -> None:
    class LostReply(BrokerFixture):
        def place(self, order: OrderRequest) -> str:
            super().place(order)
            raise OrderUncertain("응답 유실")

    broker = LostReply()
    trader, _, _ = make_trader(tmp_path, broker=broker)
    assert trader.cycle().status == "blocked"
    trader.resolve(trader.history()[0]["id"], order_id="1")
    assert trader.history()[0]["filled"] == "9"
    assert trader.cycle().status == "ok"
    assert len(broker.calls) == 1


def test_ai_sees_current_quote_and_completed_daily_data_together(tmp_path) -> None:
    class InspectInput(AdvisorFixture):
        def propose(self, candidates: list[Candidate], account: Account) -> Plan:
            assert candidates[0].current_price == D("99.99")
            assert candidates[0].current_at == NOW
            assert candidates[0].as_of == date(2026, 10, 28)
            return Plan(proposals=[])

    trader, _, _ = make_trader(tmp_path, advisor=InspectInput())
    assert trader.cycle().status == "ok"


def test_skill_daily_breakout_excludes_unfinished_today_bar(tmp_path) -> None:
    class WithTodayBar(MarketFixture):
        def candles(self, symbol):
            return [Candle(date(2026, 10, 29), D(99999), D(999999))] + super().candles(symbol)

    class CheckSetup(AdvisorFixture):
        def propose(self, candidates, account):
            assert candidates[0].close == D(100)
            assert candidates[0].closing_high20 == D("99.9")
            assert "breakout_20d" in candidates[0].setups
            return Plan(proposals=[])

    trader, _, _ = make_trader(tmp_path, market=WithTodayBar(), advisor=CheckSetup())
    assert trader.cycle().status == "ok"

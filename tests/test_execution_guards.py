from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal as D

import pytest
from test_cycle import (
    NOW,
    AdvisorFixture,
    BrokerFixture,
    MarketFixture,
    make_trader,
)

from us_trader.domain import (
    ApiError,
    Book,
    Calendar,
    Position,
    Quote,
    TradingError,
)


@pytest.mark.parametrize("at", [None, NOW - timedelta(seconds=61), NOW + timedelta(seconds=3)])
def test_invalid_quote_time_prevents_orders(tmp_path, at) -> None:
    class BadQuote(MarketFixture):
        def quotes(self, symbols):
            return {s: Quote(s, D(100), at) for s in symbols}

    trader, broker, _ = make_trader(tmp_path, market=BadQuote())
    assert trader.cycle().status == "blocked"
    assert broker.calls == []


@pytest.mark.parametrize(
    "book",
    [
        Book(D(101), D(100), NOW),
        Book(D(99), D(100), None),
        Book(D(0), D(100), NOW),
        Book(D(99), D(100), NOW, "KRW"),
    ],
)
def test_invalid_orderbook_prevents_orders(tmp_path, book) -> None:
    class BadBook(MarketFixture):
        def book(self, symbol):
            return book

    trader, broker, _ = make_trader(tmp_path, market=BadBook())
    assert trader.cycle().status == "blocked"
    assert broker.calls == []


@pytest.mark.parametrize(
    "proposals",
    [
        [{"symbol": "UNKNOWN", "action": "buy", "fraction": 1, "reason": "x"}],
        [{"symbol": "ACME", "action": "buy", "fraction": True, "reason": "x"}],
        [{"symbol": "ACME", "action": "buy", "fraction": float("nan"), "reason": "x"}],
        [{"symbol": "ACME", "action": "buy", "fraction": -0.1, "reason": "x"}],
        [{"symbol": "ACME", "action": "buy", "fraction": 1.01, "reason": "x"}],
        [
            {"symbol": "ACME", "action": "buy", "fraction": 0.5, "reason": "x"},
            {"symbol": "ACME", "action": "buy", "fraction": 0.5, "reason": "x"},
        ],
    ],
)
def test_invalid_ai_plan_never_places_an_order(tmp_path, proposals) -> None:
    trader, broker, _ = make_trader(tmp_path, advisor=AdvisorFixture({"proposals": proposals}))
    assert trader.cycle().status == "blocked"
    assert broker.calls == []


def test_ai_cannot_allocate_more_than_available_cash(tmp_path) -> None:
    class TwoStocks(MarketFixture):
        def universe(self):
            return [self.stock("ACME"), self.stock("SECOND")]

    plan = {
        "proposals": [
            {"symbol": "ACME", "action": "buy", "fraction": 0.6, "reason": "x"},
            {"symbol": "SECOND", "action": "buy", "fraction": 0.6, "reason": "x"},
        ]
    }
    trader, broker, _ = make_trader(tmp_path, market=TwoStocks(), advisor=AdvisorFixture(plan))
    assert trader.cycle().status == "blocked"
    assert broker.calls == []


@pytest.mark.parametrize("cash", [D(0), D(100)])
def test_insufficient_cash_skips_integer_share_purchase(tmp_path, cash) -> None:
    broker = BrokerFixture()
    broker.cash = cash
    trader, _, _ = make_trader(tmp_path, broker=broker)
    report = trader.cycle()
    assert report.status == "ok"
    assert broker.calls == []
    assert "수량 부족" in report.skipped[0]


def test_deposit_does_not_replay_same_cycle_order(tmp_path) -> None:
    trader, broker, _ = make_trader(tmp_path)
    assert trader.cycle().status == "ok"
    broker.cash += D(1000)
    report = trader.cycle()
    assert report.status == "ok"
    assert len(broker.calls) == 1
    assert "이미 처리" in report.skipped[0]


def test_sell_is_limited_by_actual_sellable_quantity(tmp_path) -> None:
    class ReservedShares(BrokerFixture):
        def sellable(self, symbol):
            return D(3)

    broker = ReservedShares()
    broker.positions["ACME"] = Position("ACME", D(10), D(80))
    plan = {"proposals": [{"symbol": "ACME", "action": "sell", "fraction": 1, "reason": "x"}]}
    trader, _, _ = make_trader(tmp_path, broker=broker, advisor=AdvisorFixture(plan))
    assert trader.cycle().status == "ok"
    assert broker.calls[0].quantity == 3
    assert broker.positions["ACME"].quantity == 7


def test_market_can_close_during_ai_inference(tmp_path) -> None:
    clock = [NOW]

    class SlowAdvisor(AdvisorFixture):
        def propose(self, candidates, account):
            clock[0] = NOW.replace(hour=20, minute=1)
            return super().propose(candidates, account)

    trader, broker, _ = make_trader(tmp_path, advisor=SlowAdvisor())
    trader.clock = lambda: clock[0]
    assert trader.cycle().submitted == []
    assert broker.calls == []


def test_holiday_and_final_minute_do_not_invoke_ai(tmp_path) -> None:
    class Holiday(MarketFixture):
        def calendar(self, day):
            return Calendar(day, date(2026, 10, 28), None, None)

    trader, broker, advisor = make_trader(tmp_path, market=Holiday())
    assert trader.cycle().status == "market_closed"
    assert broker.calls == [] and advisor.calls == 0
    trader, broker, advisor = make_trader(tmp_path, now=NOW.replace(hour=19, minute=59))
    assert trader.cycle().status == "market_closed"
    assert advisor.calls == 0


def test_partial_fill_reconciles_across_restart_without_double_counting(tmp_path) -> None:
    class Partial(BrokerFixture):
        def place(self, request):
            oid = super().place(request)
            self.positions["ACME"] = Position("ACME", D(3), D(100))
            self.cash = D("699.7")
            self.orders[oid] = replace(self.orders[oid], status="PARTIAL_FILLED", filled=D(3))
            return oid

    broker = Partial()
    trader, _, _ = make_trader(tmp_path, broker=broker)
    assert trader.cycle().status == "ok"
    assert trader.history()[0]["filled"] == "3"
    restarted, _, _ = make_trader(
        tmp_path, broker=broker, advisor=AdvisorFixture({"proposals": []})
    )
    assert restarted.cycle().status == "ok"
    assert restarted.history()[0]["filled"] == "3"
    broker.cash = D("99.1")
    broker.positions["ACME"] = Position("ACME", D(9), D(100))
    broker.orders["1"] = replace(broker.orders["1"], status="FILLED", filled=D(9))
    assert restarted.cycle().status == "ok"
    assert restarted.history()[0]["filled"] == "9"
    assert len(broker.calls) == 1


def test_manual_position_change_pauses_until_explicit_adoption(tmp_path) -> None:
    trader, broker, _ = make_trader(tmp_path)
    assert trader.cycle().status == "ok"
    broker.positions["ACME"] = Position("ACME", D(12), D(100))
    assert trader.cycle().status == "blocked"
    trader.adopt()
    trader.advisor = AdvisorFixture({"proposals": []})
    assert trader.cycle().status == "ok"
    assert len(broker.calls) == 1


@pytest.mark.parametrize("status,expected", [(400, "REJECTED"), (503, "UNKNOWN"), (408, "UNKNOWN")])
def test_broker_rejection_and_uncertain_error_are_distinguished(tmp_path, status, expected) -> None:
    class Reject(BrokerFixture):
        def place(self, request):
            self.calls.append(request)
            raise ApiError(status, "fixture-error")

    trader, broker, _ = make_trader(tmp_path, broker=Reject())
    assert trader.cycle().status == "blocked"
    assert trader.history()[0]["status"] == expected
    assert len(broker.calls) == 1


def test_another_running_instance_cannot_trade(tmp_path) -> None:
    trader, broker, _ = make_trader(tmp_path)
    with trader.store.exclusive():
        with pytest.raises(TradingError, match="중복 실행"):
            trader.cycle()
    assert broker.calls == []


def test_unsupported_stock_after_daily_scan_cannot_be_bought(tmp_path) -> None:
    class ChangedStock(MarketFixture):
        def stock(self, symbol):
            return replace(super().stock(symbol), eligible=False)

    trader, broker, _ = make_trader(tmp_path, market=ChangedStock())
    assert trader.cycle().submitted == []
    assert broker.calls == []

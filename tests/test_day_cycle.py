from dataclasses import replace
from datetime import timedelta
from decimal import Decimal as D

from test_cycle import NOW, AdvisorFixture, BrokerFixture, MarketFixture, make_trader

from us_trader.domain import Bar, Book, Quote


class DayMarket(MarketFixture):
    def __init__(self):
        self.now = NOW
        self.price = D(101)
        self.hole = False

    def quotes(self, symbols):
        return {s: Quote(s, self.price, self.now) for s in symbols}

    def book(self, symbol):
        return Book(self.price - D("0.01"), self.price + D("0.01"), self.now)

    def minutes(self, symbol, start, end):
        count = int((end - start).total_seconds() // 60)
        result = []
        for i in range(1, count + 1):
            at = start + timedelta(minutes=i)
            if self.hole and i == 7:
                continue
            close = D(101) if at >= NOW else D("99.5")
            result.append(Bar(at, D("99.5"), max(D(100), close + D("0.1")), D(99), close, D(10000)))
        return result


def day_trader(tmp_path, *, market=None, broker=None, advisor=None):
    market = market or DayMarket()
    trader, broker, advisor = make_trader(tmp_path, market=market, broker=broker, advisor=advisor)
    trader.settings = replace(trader.settings, trading_style="day")
    trader.clock = lambda: market.now
    return trader, broker, advisor, market


def test_day_waits_for_completed_opening_range_and_first_confirmation_bar(tmp_path):
    trader, broker, advisor, market = day_trader(tmp_path)
    market.now = NOW.replace(hour=13, minute=44)
    report = trader.cycle()
    assert report.status == "waiting_for_opening_range"
    assert broker.calls == []
    assert advisor.calls == 0


def test_day_entry_uses_completed_five_minute_breakout_and_records_exit_levels(tmp_path):
    class InspectSignal(AdvisorFixture):
        def propose(self, candidates, account, *, deadline=None):
            assert candidates[0].intraday is not None
            assert candidates[0].intraday.opening_high == D(100)
            assert candidates[0].intraday.trigger_at == NOW
            return super().propose(candidates, account)

    trader, broker, _, _ = day_trader(tmp_path, advisor=InspectSignal())
    assert trader.cycle().status == "ok"
    assert broker.calls[0].quantity == 9
    assert trader.plans()["ACME"]["stop"] == "99.50"
    assert trader.plans()["ACME"]["target"] == "104.03"


def test_day_flattens_before_close_without_waiting_for_ai(tmp_path):
    trader, broker, advisor, market = day_trader(tmp_path)
    assert trader.cycle().status == "ok"
    market.now = NOW.replace(hour=19, minute=56)
    report = trader.cycle()
    assert report.status == "day_exiting"
    assert broker.calls[-1].side == "SELL"
    assert broker.calls[-1].quantity == 9
    assert broker.account().positions == {}
    assert advisor.calls == 1


def test_day_cancels_remaining_partial_buy_then_sells_only_filled_shares(tmp_path):
    class PartialBuy(BrokerFixture):
        def __init__(self):
            super().__init__()
            self.cancel_calls = []

        def place(self, request):
            oid = super().place(request)
            if request.side == "BUY":
                self.positions[request.symbol] = replace(
                    self.positions[request.symbol], quantity=D(3)
                )
                self.orders[oid] = replace(self.orders[oid], status="PARTIAL_FILLED", filled=D(3))
                self.cash = D(600)
            return oid

        def cancel(self, order_id):
            self.cancel_calls.append(order_id)
            self.orders[order_id] = replace(self.orders[order_id], status="CANCELED")
            return "new-cancel-operation-id"

    trader, broker, _, market = day_trader(tmp_path, broker=PartialBuy())
    assert trader.cycle().status == "ok"
    market.now = NOW.replace(hour=19, minute=56)
    assert trader.cycle().status == "day_exiting"
    assert broker.cancel_calls == ["1"]
    assert broker.calls[-1].side == "SELL" and broker.calls[-1].quantity == 3
    assert broker.account().positions == {}


def test_day_waits_for_actual_cancel_confirmation_before_selling(tmp_path):
    class PendingCancel(BrokerFixture):
        def __init__(self):
            super().__init__()
            self.cancel_calls = 0

        def place(self, request):
            oid = super().place(request)
            if request.side == "BUY":
                self.positions[request.symbol] = replace(
                    self.positions[request.symbol], quantity=D(3)
                )
                self.orders[oid] = replace(self.orders[oid], status="PARTIAL_FILLED", filled=D(3))
                self.cash = D(600)
            return oid

        def cancel(self, order_id):
            self.cancel_calls += 1
            return "cancel-accepted-but-pending"

    trader, broker, _, market = day_trader(tmp_path, broker=PendingCancel())
    trader.cycle()
    market.now = NOW.replace(hour=19, minute=56)
    assert trader.cycle().status == "waiting_for_cancel"
    assert trader.cycle().status == "waiting_for_cancel"
    assert len(broker.calls) == 1 and broker.cancel_calls == 1
    broker.orders["1"] = replace(broker.orders["1"], status="CANCELED")
    assert trader.cycle().status == "day_exiting"
    assert broker.calls[-1].quantity == 3


def test_missing_opening_minute_and_stale_trigger_do_not_enter(tmp_path):
    trader, broker, advisor, market = day_trader(tmp_path)
    market.hole = True
    assert trader.cycle().status == "no_day_setups"
    assert broker.calls == [] and advisor.calls == 0
    market.hole = False
    market.now = NOW + timedelta(minutes=10)
    assert trader.cycle().status == "no_day_setups"
    assert broker.calls == []


def test_cannot_change_strategy_while_a_position_is_open(tmp_path):
    trader, broker, _, _ = day_trader(tmp_path)
    trader.cycle()
    trader.settings = replace(trader.settings, trading_style="swing")
    assert trader.cycle().status == "blocked"
    assert len(broker.calls) == 1

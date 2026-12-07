import json
from dataclasses import replace
from datetime import datetime, timedelta
from decimal import Decimal as D

import httpx
import pytest
from test_cycle import NOW, BrokerFixture
from test_day_cycle import DayMarket, day_trader

from us_trader.config import Settings
from us_trader.domain import ApiError, OrderUncertain
from us_trader.ollama import Ollama
from us_trader.toss import Toss


def test_day_rest_paginates_200_minute_bars_and_deduplicates_inclusive_boundary(tmp_path):
    at = NOW.replace(hour=19)
    start = NOW.replace(hour=13, minute=30)
    count = int((at - start).total_seconds() // 60)
    rows = []
    for i in range(1, count + 1):
        close = D(101) if i == count else D("99.5")
        rows.append(
            {
                "timestamp": (start + timedelta(minutes=i)).isoformat(),
                "openPrice": "99.5",
                "highPrice": str(max(D(100), close + D("0.1"))),
                "lowPrice": "99",
                "closePrice": str(close),
                "volume": "10000",
                "currency": "USD",
            }
        )
    pages = []

    def handler(request):
        if request.url.path == "/oauth2/token":
            return httpx.Response(200, json={"access_token": "fixture", "expires_in": 86400})
        assert request.url.params["interval"] == "1m"
        before = datetime.fromisoformat(request.url.params["before"])
        available = [r for r in reversed(rows) if datetime.fromisoformat(r["timestamp"]) <= before]
        result = available[:200]
        pages.append(result)
        return httpx.Response(
            200,
            json={
                "result": {
                    "candles": result,
                    "nextBefore": result[-1]["timestamp"] if len(available) > 200 else None,
                }
            },
        )

    api = Toss(
        replace(Settings(), client_id="fixture", client_secret="fixture"),
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        throttle=False,
    )

    class PagedMarket(DayMarket):
        def minutes(self, symbol, start, end):
            return api.minutes(symbol, start, end)

    market = PagedMarket()
    market.now = at
    trader, broker, _, _ = day_trader(tmp_path, market=market)
    assert trader.cycle().status == "ok"
    assert len(pages) == 2
    assert pages[0][-1]["timestamp"] == pages[1][0]["timestamp"]
    assert broker.calls[0].quantity == 9


def test_day_stop_and_target_trigger_exit_without_new_ai_decision(tmp_path):
    for name, price in [("stop", D(98)), ("target", D(105))]:
        trader, broker, advisor, market = day_trader(tmp_path / name)
        assert trader.cycle().status == "ok"
        market.now += timedelta(minutes=5)
        market.price = price
        assert trader.cycle().status == "day_exiting"
        assert broker.calls[-1].side == "SELL"
        assert advisor.calls == 1
        assert broker.account().positions == {}


def test_day_uses_early_close_calendar_for_flattening(tmp_path):
    class EarlyClose(DayMarket):
        def calendar(self, day):
            return replace(super().calendar(day), end=NOW.replace(hour=17))

    trader, broker, _, market = day_trader(tmp_path, market=EarlyClose())
    trader.cycle()
    market.now = NOW.replace(hour=16, minute=56)
    assert trader.cycle().status == "day_exiting"
    assert broker.account().positions == {}


def test_day_leftover_after_pc_was_off_exits_next_session_before_entry_window(tmp_path):
    class FollowingDay(DayMarket):
        def calendar(self, day):
            base = super().calendar(day)
            return replace(
                base,
                day=day,
                previous=day - timedelta(days=1),
                start=base.start.replace(day=day.day),
                end=base.end.replace(day=day.day),
            )

    market = FollowingDay()
    trader, broker, advisor, _ = day_trader(tmp_path, market=market)
    assert trader.cycle().status == "ok"
    market.now = NOW.replace(day=30, hour=13, minute=35)
    assert trader.cycle().status == "day_exiting"
    assert advisor.calls == 1
    assert broker.account().positions == {}


def test_day_retries_rejected_cancel_on_next_cycle_instead_of_waiting_forever(tmp_path):
    class RetryCancel(BrokerFixture):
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
            if self.cancel_calls == 1:
                raise ApiError(429, "too-many-requests")
            self.orders[order_id] = replace(self.orders[order_id], status="CANCELED")
            return "confirmed-cancel"

    trader, broker, _, market = day_trader(tmp_path, broker=RetryCancel())
    trader.cycle()
    market.now = NOW.replace(hour=19, minute=56)
    assert trader.cycle().status == "blocked"
    assert trader.cycle().status == "day_exiting"
    assert broker.cancel_calls == 2
    assert broker.account().positions == {}


@pytest.mark.parametrize("failure", ["operation_rejected", "reply_lost"])
def test_day_recovers_cancel_operation_rejection_or_lost_reply_after_restart(tmp_path, failure):
    class InterruptedCancel(BrokerFixture):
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
            if self.cancel_calls == 1:
                if failure == "reply_lost":
                    raise OrderUncertain("cancel reply lost")
                return "rejected-operation"
            self.orders[order_id] = replace(self.orders[order_id], status="CANCELED")
            return "confirmed-operation"

        def order(self, order_id):
            if order_id == "rejected-operation":
                return replace(self.orders["1"], order_id=order_id, status="CANCEL_REJECTED")
            return super().order(order_id)

    market = DayMarket()
    broker = InterruptedCancel()
    trader, _, _, _ = day_trader(tmp_path, market=market, broker=broker)
    trader.cycle()
    market.now = NOW.replace(hour=19, minute=56)
    assert trader.cycle().status == ("blocked" if failure == "reply_lost" else "waiting_for_cancel")
    trader.store.close()
    restarted, _, _, _ = day_trader(tmp_path, market=market, broker=broker)
    if failure == "reply_lost":
        assert restarted.cycle().status == "waiting_for_cancel"
        assert broker.cancel_calls == 1
        market.now += timedelta(seconds=61)
    assert restarted.cycle().status == "day_exiting"
    assert broker.cancel_calls == 2
    assert broker.calls[-1].quantity == 3
    assert broker.account().positions == {}


def test_day_ai_deadline_preserves_time_for_closing_exit(tmp_path):
    trader, broker, _, market = day_trader(tmp_path)
    assert trader.cycle().status == "ok"
    market.now = NOW.replace(hour=19, minute=54)
    chats = []

    def handler(request):
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "fixture"})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:8b"}]})
        if request.url.path == "/api/show":
            return httpx.Response(200, json={})
        chats.append(request)
        assert request.extensions["timeout"]["read"] <= 60
        market.now = NOW.replace(hour=19, minute=55)
        return httpx.Response(
            200,
            json={
                "message": {
                    "content": json.dumps(
                        {"scores": [{"symbol": "ACME", "score": 0.5, "reason": "fixture"}]}
                    )
                }
            },
        )

    trader.advisor = Ollama(
        trader.settings,
        client=httpx.Client(
            base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(handler)
        ),
        clock=lambda: market.now,
    )
    assert trader.cycle().status == "day_exiting"
    assert len(chats) == 1
    assert broker.calls[-1].side == "SELL"
    assert broker.account().positions == {}


def test_day_analysis_that_returns_late_still_exits_in_last_regular_minute(tmp_path):
    trader, broker, advisor, market = day_trader(tmp_path)
    trader.cycle()
    market.now = NOW.replace(hour=19, minute=54)

    class SlowAdvisor:
        def propose(self, candidates, account, *, deadline=None):
            market.now = NOW.replace(hour=19, minute=59, second=10)
            return advisor.propose(candidates, account)

    trader.advisor = SlowAdvisor()
    assert trader.cycle().status == "day_exiting"
    assert broker.account().positions == {}

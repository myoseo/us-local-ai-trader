import json
from dataclasses import replace
from datetime import timedelta

import httpx
import pytest
from test_cycle import AdvisorFixture, make_trader
from test_day_cycle import DayMarket
from test_portfolio_cycle import make_portfolio

from us_trader.config import Settings
from us_trader.domain import Stock
from us_trader.ollama import Ollama


def test_combined_swing_finishes_fifty_candidates_before_next_day_check(tmp_path):
    class FiftyStocks(DayMarket):
        def universe(self):
            return [
                Stock(symbol, symbol, "NASDAQ", True)
                for symbol in ["ACME", *(f"S{i:02}" for i in range(48)), "UNH"]
            ]

    market = FiftyStocks()
    started = market.now
    chats = []

    def handler(request):
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "fixture"})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:8b"}]})
        if request.url.path == "/api/show":
            return httpx.Response(200, json={})
        body = json.loads(request.content)
        data = json.loads(body["messages"][1]["content"])["current_data"]
        seconds = 18 if isinstance(data, list) else 20
        market.now += timedelta(seconds=seconds)
        if request.extensions["timeout"]["read"] < seconds:
            raise httpx.ReadTimeout("fixture: shared analysis deadline", request=request)
        chats.append(body)
        result = (
            {"scores": [{"symbol": c["symbol"], "score": 0.5, "reason": "수치 비교"} for c in data]}
            if isinstance(data, list)
            else {"proposals": []}
        )
        return httpx.Response(200, json={"message": {"content": json.dumps(result)}})

    ai = Ollama(
        Settings(data_dir=tmp_path),
        clock=lambda: market.now,
        client=httpx.Client(
            base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(handler)
        ),
    )
    portfolio, broker, day_ai, _ = make_portfolio(
        tmp_path,
        market=market,
        advisors={"swing": ai, "day": AdvisorFixture({"proposals": []})},
    )
    try:
        reports = portfolio.cycle()
        assert reports["swing"].status == "ok", reports["swing"].skipped
        assert len(chats) == 11
        record_path = next((tmp_path / "판단기록").glob("*_UNH-*.json"))
        record = json.loads(record_path.read_text(encoding="utf-8"))
        assert record["analysis_status"] == "ok"
        assert market.now - started < timedelta(minutes=5)
        assert day_ai["day"].calls == 1
        assert broker.calls == []
    finally:
        ai.close()
        portfolio.close()
        portfolio.store.close()


@pytest.mark.parametrize("style,label", [("swing", "스윙"), ("day", "단타")])
@pytest.mark.parametrize("failure", ["timeout", "late_response"])
def test_analysis_deadline_error_uses_actual_style(tmp_path, style, label, failure):
    market = DayMarket()

    def handler(request):
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "fixture"})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:8b"}]})
        if request.url.path == "/api/show":
            return httpx.Response(200, json={})
        if failure == "timeout":
            raise httpx.ReadTimeout("fixture", request=request)
        market.now += timedelta(seconds=11)
        return httpx.Response(200, json={"message": {"content": '{"scores": []}'}})

    ai = Ollama(
        Settings(data_dir=tmp_path, trading_style=style),
        clock=lambda: market.now,
        client=httpx.Client(
            base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(handler)
        ),
    )
    trader, broker, _ = make_trader(tmp_path, market=market, advisor=ai)
    trader.settings = replace(trader.settings, trading_style=style)
    trader.clock = lambda: market.now
    try:
        report = trader.cycle(deadline=market.now + timedelta(seconds=10))
        assert report.status == "blocked"
        assert report.skipped[0].startswith(f"{label} AI")
        record_path = next((tmp_path / "판단기록").glob("*.json"))
        record = json.loads(record_path.read_text(encoding="utf-8"))
        assert record["error"].startswith(f"{label} AI")
        assert record["judgment"] is None
        assert broker.calls == []
    finally:
        ai.close()
        trader.store.close()


@pytest.mark.parametrize(
    "interval,start,day_elapsed,expected_seconds",
    [
        (5, (15, 0), 0, 270),
        (1, (15, 0), 0, 30),
        (5, (15, 0), 90, 180),
        (5, (19, 54), 0, 60),
    ],
)
def test_swing_budget_reserves_next_day_check_and_market_close(
    tmp_path, interval, start, day_elapsed, expected_seconds
):
    market = DayMarket()
    market.now = market.now.replace(hour=start[0], minute=start[1])
    seen = []

    class DayAdvisor(AdvisorFixture):
        def propose(self, candidates, account, *, deadline=None):
            assert deadline - market.now <= timedelta(seconds=120)
            market.now += timedelta(seconds=day_elapsed)
            return super().propose(candidates, account, deadline=deadline)

    class SwingAdvisor(AdvisorFixture):
        def propose(self, candidates, account, *, deadline=None):
            seen.append((deadline - market.now).total_seconds())
            return super().propose(candidates, account, deadline=deadline)

    portfolio, broker, _, _ = make_portfolio(
        tmp_path,
        market=market,
        advisors={
            "swing": SwingAdvisor({"proposals": []}),
            "day": DayAdvisor({"proposals": []}),
        },
    )
    portfolio.settings = replace(portfolio.settings, day_interval_minutes=interval)
    portfolio.traders["day"].settings = replace(
        portfolio.traders["day"].settings, day_interval_minutes=interval
    )
    try:
        portfolio.cycle()
        assert seen == [expected_seconds]
        assert broker.calls == []
    finally:
        portfolio.close()
        portfolio.store.close()

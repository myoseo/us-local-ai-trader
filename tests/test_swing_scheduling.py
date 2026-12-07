import json
from datetime import timedelta

import httpx
from test_cycle import AdvisorFixture
from test_day_cycle import DayMarket
from test_portfolio_cycle import make_portfolio

from us_trader.config import Settings
from us_trader.domain import Stock
from us_trader.ollama import Ollama


def test_swing_waits_for_next_day_check_instead_of_timing_out_in_short_tail(tmp_path):
    class FiftyStocks(DayMarket):
        def universe(self):
            return [
                Stock(symbol, symbol, "NASDAQ", True)
                for symbol in ["ACME", *(f"S{i:02}" for i in range(48)), "SPCX"]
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
        seconds = 4 if isinstance(data, list) else 30
        market.now += timedelta(seconds=seconds)
        chats.append(request)
        if request.extensions["timeout"]["read"] < seconds:
            raise httpx.ReadTimeout(
                "fixture: final plan exceeds the short remaining slot", request=request
            )
        result = (
            {"scores": [{"symbol": c["symbol"], "score": 0.5, "reason": "수치 확인"} for c in data]}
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
    portfolio, broker, advisors, _ = make_portfolio(
        tmp_path,
        market=market,
        advisors={"swing": ai, "day": AdvisorFixture({"proposals": []})},
    )
    portfolio.store.put(
        "strategy_next_due",
        {"swing": started.isoformat(), "day": (started + timedelta(seconds=90)).isoformat()},
    )
    try:
        reports = portfolio.cycle()
        assert reports["swing"].status == "waiting_for_day_check", reports["swing"].skipped
        assert chats == []
        assert not list((tmp_path / "판단기록").glob("*.json"))
        assert portfolio.store.get("strategy_next_due")["swing"] == started.isoformat()

        market.now = started + timedelta(seconds=90)
        reports = portfolio.cycle()
        assert reports["swing"].status == "ok", reports["swing"].skipped
        assert advisors["day"].calls == 1
        assert len(chats) == 11
        records = [
            json.loads(p.read_text(encoding="utf-8"))
            for p in (tmp_path / "판단기록").glob("*.json")
        ]
        assert len(records) == 50
        assert all(r["analysis_status"] == "ok" for r in records)
        assert next(r for r in records if r["symbol"] == "SPCX")["judgment_kind"] == "ranking_only"
        assert broker.calls == []
    finally:
        ai.close()
        portfolio.close()
        portfolio.store.close()

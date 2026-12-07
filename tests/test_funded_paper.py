import json
from dataclasses import replace
from datetime import timedelta
from decimal import Decimal as D

import httpx
import pytest
from test_cycle import NOW, AdvisorFixture, MarketFixture
from test_day_cycle import DayMarket

from us_trader import cli
from us_trader.config import Settings
from us_trader.domain import Candidate, OrderRequest, Quote, Stock, TradingError
from us_trader.engine import Trader
from us_trader.ollama import Ollama
from us_trader.paper import PaperBroker
from us_trader.store import Store
from us_trader.toss import Toss


def test_normal_combined_paper_uses_only_readonly_usd_funds(tmp_path, monkeypatch):
    settings = Settings(
        data_dir=tmp_path,
        trading_style="both",
        client_id="id",
        client_secret="secret",
        account_seq="7",
    )
    legacy = Store(tmp_path / "paper")
    PaperBroker(legacy, lambda: NOW)
    legacy.close()
    calls = []

    def handler(request):
        calls.append((request.method, request.url.path))
        if request.url.path == "/oauth2/token":
            return httpx.Response(200, json={"access_token": "fixture", "expires_in": 3600})
        assert request.headers["X-Tossinvest-Account"] == "7"
        assert request.url.params["currency"] == "USD"
        return httpx.Response(
            200, json={"result": {"currency": "USD", "cashBuyingPower": "375.25"}}
        )

    def api(settings, *, read_only):
        assert read_only
        return Toss(
            settings,
            client=httpx.Client(transport=httpx.MockTransport(handler)),
            read_only=read_only,
            throttle=False,
        )

    monkeypatch.setattr(cli, "Toss", api)
    with cli.resources(settings, "paper") as (portfolio, _):
        snapshot = portfolio.snapshot()
        assert snapshot["account_available_cash"] == "375.25"
        assert snapshot["toss_funding"]["opening_cash"] == "375.25"
        assert [snapshot["strategies"][s]["available_cash"] for s in ("swing", "day")] == [
            "375.25000000",
            "375.25000000",
        ]
        assert snapshot["shared_available_cash"] == "375.25000000"
        assert portfolio.store.root == tmp_path / "paper-toss"
    assert calls == [("POST", "/oauth2/token"), ("GET", "/api/v1/buying-power")]
    legacy = Store(tmp_path / "paper")
    assert legacy.get("paper")["cash"] == "10000"
    legacy.close()


def test_paper_cash_flow_survives_restart_withdrawal_zero_and_funding_failure(tmp_path):
    store = Store(tmp_path / "paper-toss")
    balance = D("250")
    at = NOW

    def funds():
        if balance is None:
            raise TradingError("조회 실패")
        return balance

    def broker():
        return PaperBroker(store, lambda: at, cash_source=funds, identity="paper:toss:7")

    paper = broker()
    paper.place(OrderRequest("a", "ACME", "BUY", 2, D("100")))
    assert paper.account().cash == D("49.80")
    paper = broker()
    assert paper.account().cash == D("49.80")
    at += timedelta(seconds=31)
    balance = None
    with pytest.raises(TradingError, match="조회 실패"):
        paper.account()
    balance = D("0")
    assert paper.account().cash == 0
    assert paper.account().positions["ACME"].quantity == 2
    paper.place(OrderRequest("b", "ACME", "SELL", 1, D("150")))
    balance = D("300")
    at += timedelta(seconds=31)
    assert paper.account().cash == D("249.65")
    paper.place(OrderRequest("c", "ACME", "SELL", 1, D("150")))
    assert paper.account().cash == D("300")
    assert paper.account().positions == {}
    with pytest.raises(TradingError, match="조회 계좌"):
        PaperBroker(store, lambda: at, cash_source=funds, identity="paper:toss:8")
    store.close()


def test_affordable_candidates_follow_current_cash_without_rebuilding_daily_cache(tmp_path):
    from dataclasses import asdict

    class Prices(MarketFixture):
        prices = {"HIGH": D("90"), "MID": D("35"), "LOW": D("15")}

        def universe(self):
            return [Stock(symbol, symbol, "NASDAQ", True) for symbol in self.prices]

        def quotes(self, symbols):
            return {s: Quote(s, self.prices[s], at[0]) for s in symbols}

    class Inspect(AdvisorFixture):
        def __init__(self):
            super().__init__({"proposals": []})
            self.seen = []

        def propose(self, candidates, account, *, deadline=None):
            self.seen.append([c.stock.symbol for c in candidates])
            return super().propose(candidates, account, deadline=deadline)

    at = [NOW]
    funds = [D("37.75")]
    store = Store(tmp_path / "paper-toss")
    market = Prices()
    broker = PaperBroker(store, lambda: at[0], cash_source=lambda: funds[0],
                         identity="paper:toss:7")
    advisor = Inspect()
    settings = Settings(data_dir=tmp_path, candidate_count=2)
    trader = Trader(market, broker, advisor, store, settings, lambda: at[0])
    cutoff = market.calendar(NOW.date()).completed_day(NOW)
    stocks = market.universe()
    store.put("universe:" + str(NOW.date()), [asdict(s) for s in stocks])
    cached = [
        Candidate(stock, cutoff, market.prices[stock.symbol], D("20"), D("20"),
                  D(0), D(0), D(10000), D(volume))
        for stock, volume in zip(stocks, (300, 200, 100))
    ]
    store.put("candidates:v2:" + str(cutoff), [asdict(c) for c in cached])
    try:
        for amount, expected in [
            (D("37.75"), ["MID", "LOW"]),
            (D("100"), ["HIGH", "MID"]),
            (D("20"), ["LOW"]),
            (D("0"), None),
        ]:
            funds[0] = amount
            at[0] += timedelta(seconds=31)
            before = len(advisor.seen)
            report = trader.cycle()
            if expected is None:
                assert report.status == "no_candidates" and len(advisor.seen) == before
            else:
                assert report.status == "ok" and advisor.seen[-1] == expected
        funds[0] = D("37.75")
        market.prices["MID"] = D("40")
        at[0] += timedelta(seconds=31)
        assert trader.cycle().status == "ok"
        assert advisor.seen[-1] == ["LOW"]
        assert [c.stock.symbol for c in trader.scanner.prepare(
            market.calendar(at[0].date()), at[0], {"MID"}, D(0)
        )] == ["MID"]
        assert not store.history()
    finally:
        store.close()


def test_shortlist_keeps_affordable_candidate_and_one_share_holding(tmp_path):
    market = DayMarket()
    settings = Settings(data_dir=tmp_path, trading_style="day")
    store = Store(tmp_path / "paper-toss")
    broker = PaperBroker(store, lambda: NOW, cash_source=lambda: D("250"), identity="paper:toss:7")
    broker.place(OrderRequest("a", "HELD", "BUY", 1, D("200")))
    account = broker.account()
    seen = []

    def handler(request):
        path = request.url.path
        if path == "/api/version":
            return httpx.Response(200, json={"version": "fixture"})
        if path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:8b"}]})
        if path == "/api/show":
            return httpx.Response(200, json={})
        body = json.loads(request.content)
        data = json.loads(body["messages"][1]["content"])
        if "scores" in body["format"]["properties"]:
            result = {
                "scores": [
                    {"symbol": s, "score": -1 if s == "LOW" else 1, "reason": "순위"}
                    for s in data["allowed_symbols"]
                ]
            }
        else:
            seen.extend(data["current_data"]["candidates"])
            result = {"proposals": []}
        return httpx.Response(200, json={"message": {"content": json.dumps(result)}})

    ai = Ollama(
        settings,
        clock=lambda: NOW,
        client=httpx.Client(
            base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(handler)
        ),
    )
    try:
        trader = Trader(market, broker, ai, store, settings, lambda: NOW)
        calendar = market.calendar(NOW.date())
        original = trader.scanner.prepare(calendar, NOW)[0]
        base = trader.day.enrich([original], account, calendar, NOW)[0]
        symbols = [f"BIG{n}" for n in range(11)] + ["LOW", "HELD"]
        candidates = [
            replace(
                base,
                stock=replace(base.stock, symbol=s),
                current_price=D(10) if s == "LOW" else D(200),
            )
            for s in symbols
        ]
        # At the final quote the price has dropped below the opening high.
        market.price = D(99)
        ai.propose(candidates, account)
        by_symbol = {c["symbol"]: c for c in seen}
        assert len(by_symbol) == 11 and "LOW" in by_symbol
        held = by_symbol["HELD"]
        assert held["order_capacity"]["min_sell_fraction"] == "1.00000000"
        assert held["order_capacity"]["max_buy_shares"] == 0
        assert held["order_capacity"]["min_buy_fraction"] is None
        check = held["entry_signal_check"]
        assert check["is_fresh"] and not check["current_price_above_opening_high"]
        assert not check["buy_eligible"]
    finally:
        ai.close()
        store.close()


@pytest.mark.parametrize(("age", "eligible", "filled"), [(360, True, 1), (361, False, 0)])
def test_paper_plan_and_order_use_updated_budget_and_signal(tmp_path, age, eligible, filled):
    market = DayMarket()
    market.now = NOW + timedelta(seconds=age - 40)
    balance = D("1000")
    settings = Settings(data_dir=tmp_path, trading_style="day")
    store = Store(tmp_path / "paper-toss")
    broker = PaperBroker(
        store, lambda: market.now, cash_source=lambda: balance, identity="paper:toss:7"
    )
    seen = []

    def handler(request):
        nonlocal balance
        path = request.url.path
        if path == "/api/version":
            return httpx.Response(200, json={"version": "fixture"})
        if path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:8b"}]})
        if path == "/api/show":
            return httpx.Response(200, json={})
        body = json.loads(request.content)
        if "scores" in body["format"]["properties"]:
            market.now += timedelta(seconds=40)
            balance = D("250")
            result = {"scores": [{"symbol": "ACME", "score": 1, "reason": "돌파"}]}
        else:
            data = json.loads(body["messages"][1]["content"])["current_data"]
            seen.append(data)
            result = {
                "proposals": [
                    {
                        "symbol": "ACME",
                        "action": "buy",
                        "fraction": 0.5,
                        "reason": "같은 제안으로 주문 검사를 확인",
                    }
                ]
            }
        return httpx.Response(200, json={"message": {"content": json.dumps(result)}})

    ai = Ollama(
        settings,
        clock=lambda: market.now,
        client=httpx.Client(
            base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(handler)
        ),
    )
    try:
        report = Trader(market, broker, ai, store, settings, lambda: market.now).cycle()
        assert report.status == "ok", report.skipped
        assert len(seen) == 1 and D(seen[0]["cash_usd"]) == 250
        candidate = seen[0]["candidates"][0]
        check, capacity = candidate["entry_signal_check"], candidate["order_capacity"]
        assert check["buy_eligible"] is eligible and check["age_seconds"] == age
        assert capacity["max_buy_shares"] == 2 and capacity["min_sell_fraction"] is None
        assert D(capacity["min_buy_fraction"]) == D("0.40448404")
        assert sum(int(order["filled"]) for order in store.history()) == filled
    finally:
        ai.close()
        store.close()

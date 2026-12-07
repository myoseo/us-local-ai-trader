import json
from dataclasses import replace
from decimal import Decimal as D

import httpx
import pytest
from test_cycle import NOW, AdvisorFixture, MarketFixture, make_trader

from us_trader.toss import Toss


@pytest.mark.parametrize(
    "kind,common,leverage,allowed",
    [
        ("FOREIGN_STOCK", True, None, True),
        ("FOREIGN_ETF", False, "1", True),
        ("FOREIGN_ETF", False, "2", False),
        ("FOREIGN_ETF", False, "-1", False),
        ("ETN", False, "1", False),
        ("FOREIGN_STOCK", False, None, False),
    ],
)
def test_official_rest_shapes_complete_a_cycle_without_real_network(
    tmp_path, kind, common, leverage, allowed
) -> None:
    cash = D(1000)
    filled = D(0)
    requests = []
    candles = MarketFixture().candles("ACME")

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal cash, filled
        requests.append(request)
        path = request.url.path
        if path == "/oauth2/token":
            assert b"grant_type=client_credentials" in request.content
            return httpx.Response(200, json={"access_token": "fixture-token", "expires_in": 86400})
        assert request.headers["Authorization"] == "Bearer fixture-token"
        result = None
        if path == "/api/v1/buying-power":
            assert request.headers["X-Tossinvest-Account"] == "7"
            result = {"currency": "USD", "cashBuyingPower": str(cash)}
        elif path == "/api/v1/holdings":
            result = {
                "items": (
                    [
                        {
                            "symbol": "ACME",
                            "marketCountry": "US",
                            "currency": "USD",
                            "quantity": str(filled),
                            "averagePurchasePrice": "100",
                        }
                    ]
                    if filled
                    else []
                )
            }
        elif path == "/api/v1/orders" and request.method == "GET":
            result = {"orders": [], "hasNext": False, "nextCursor": None}
        elif path == "/api/v1/market-calendar/US":
            result = {
                "today": {
                    "date": "2026-10-29",
                    "regularMarket": {
                        "startTime": "2026-10-29T22:30:00+09:00",
                        "endTime": "2026-10-30T05:00:00+09:00",
                    },
                },
                "previousBusinessDay": {"date": "2026-10-28"},
                "nextBusinessDay": {"date": "2026-10-30"},
            }
        elif path == "/api/v1/stocks/all":
            result = [
                {
                    "symbol": "ACME",
                    "name": "fixture",
                    "securityType": "FOREIGN_STOCK",
                    "isCommonShare": True,
                    "isinCode": "US0000000000",
                }
            ]
        elif path == "/api/v1/stocks":
            result = [
                {
                    "symbol": "ACME",
                    "name": "fixture",
                    "market": "NASDAQ",
                    "securityType": kind,
                    "isCommonShare": common,
                    "status": "ACTIVE",
                    "currency": "USD",
                    "leverageFactor": leverage,
                }
            ]
        elif path == "/api/v1/candles":
            result = {
                "candles": [
                    {
                        "timestamp": f"{c.day}T00:00:00-04:00",
                        "closePrice": str(c.close),
                        "volume": str(c.volume),
                        "currency": "USD",
                    }
                    for c in candles
                ],
                "nextBefore": None,
            }
        elif path == "/api/v1/prices":
            result = [
                {
                    "symbol": "ACME",
                    "currency": "USD",
                    "lastPrice": "99.99",
                    "timestamp": NOW.isoformat(),
                }
            ]
        elif path == "/api/v1/orderbook":
            result = {
                "currency": "USD",
                "timestamp": NOW.isoformat(),
                "bids": [{"price": "99.98", "volume": "1000"}],
                "asks": [{"price": "100", "volume": "1000"}],
            }
        elif path == "/api/v1/commissions":
            result = [
                {
                    "marketCountry": "US",
                    "commissionRate": "0.001",
                    "startDate": None,
                    "endDate": None,
                }
            ]
        elif path == "/api/v1/orders" and request.method == "POST":
            data = json.loads(request.content)
            assert data["timeInForce"] == "DAY" and data["orderType"] == "LIMIT"
            assert len(data["clientOrderId"]) == 32
            assert data["quantity"] == "9"
            filled = D(data["quantity"])
            cash -= filled * D(data["price"]) * D("1.001")
            result = {"orderId": "official-fixture-order", "clientOrderId": data["clientOrderId"]}
        elif path == "/api/v1/orders/official-fixture-order":
            result = {
                "orderId": "official-fixture-order",
                "symbol": "ACME",
                "side": "BUY",
                "quantity": str(filled),
                "price": "100",
                "currency": "USD",
                "status": "FILLED",
                "orderedAt": NOW.isoformat(),
                "execution": {
                    "filledQuantity": str(filled),
                    "averageFilledPrice": "100",
                    "filledAmount": str(filled * 100),
                    "commission": str(filled * D("0.1")),
                    "tax": "0",
                },
            }
        else:
            raise AssertionError(f"Unexpected endpoint: {request.method} {path}")
        return httpx.Response(200, json={"result": result})

    settings_trader, _, _ = make_trader(tmp_path)
    settings = replace(
        settings_trader.settings,
        client_id="fixture-id",
        client_secret="fixture-secret",
        account_seq="7",
    )
    api = Toss(
        settings, client=httpx.Client(transport=httpx.MockTransport(handler)), throttle=False
    )
    trader, _, _ = make_trader(tmp_path, market=api, broker=api, advisor=AdvisorFixture())
    report = trader.cycle()
    assert report.status == ("ok" if allowed else "no_candidates")
    assert len(report.submitted) == (1 if allowed else 0)
    assert cash == (D("99.100") if allowed else D(1000))
    if allowed:
        row = trader.history()[0]
        assert D(row["filled_amount"]) == 900 and D(row["commission"]) == D("0.9")
        assert D(row["tax"]) == 0
    assert len([r for r in requests if r.method == "POST" and r.url.path.endswith("/orders")]) == (
        1 if allowed else 0
    )

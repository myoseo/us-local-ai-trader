from __future__ import annotations

import re
import time
from datetime import date, datetime
from decimal import Decimal
from typing import Any
from urllib.parse import quote

import httpx

from .config import Settings
from .domain import (
    EASTERN,
    OPERATION_FAILURE_STATUSES,
    Account,
    ApiError,
    Bar,
    Book,
    Calendar,
    Candle,
    DataError,
    OrderRequest,
    OrderState,
    OrderUncertain,
    Position,
    Quote,
    Stock,
    TradingError,
    number,
    timestamp,
)

BASE_URL = "https://openapi.tossinvest.com"
US_MARKETS = ("NYSE", "NASDAQ", "AMEX", "US_ETC")


class Toss:
    def __init__(
        self,
        settings: Settings,
        *,
        client: httpx.Client | None = None,
        throttle: bool = True,
        read_only: bool = False,
    ) -> None:
        settings.require_toss(account=False)
        self.settings = settings
        self.identity = "toss:" + settings.account_seq
        self.client = client or httpx.Client(
            timeout=httpx.Timeout(20, connect=5), trust_env=False, follow_redirects=False
        )
        self.throttle = throttle
        self.read_only = read_only
        self._token = ""
        self._expires = 0.0
        self._next: dict[str, float] = {}

    def close(self) -> None:
        self.client.close()

    def _authenticate(self) -> None:
        if self._token and time.monotonic() < self._expires:
            return
        try:
            response = self.client.post(
                BASE_URL + "/oauth2/token",
                data={
                    "grant_type": "client_credentials",
                    "client_id": self.settings.client_id,
                    "client_secret": self.settings.client_secret,
                },
            )
        except httpx.HTTPError as exc:
            raise TradingError("토스 인증 서버에 연결하지 못했습니다.") from exc
        if response.status_code != 200:
            raise ApiError(response.status_code, "authentication-failed")
        try:
            body = response.json()
            token = body["access_token"]
            expires = number(body["expires_in"])
            if not isinstance(token, str) or not token or expires <= 60:
                raise DataError("인증 응답이 올바르지 않습니다.")
        except (ValueError, KeyError, TypeError) as exc:
            raise DataError("인증 응답 형식이 올바르지 않습니다.") from exc
        self._token = token
        self._expires = time.monotonic() + float(expires) - 60

    def _pace(self, path: str) -> None:
        if not self.throttle:
            return
        if path.endswith("/stocks/all"):
            group, interval = "all", 1.1
        elif path.endswith("/stocks"):
            group, interval = "stocks", 0.22
        elif path.endswith("/candles"):
            group, interval = "chart", 0.06
        elif path.endswith(("/prices", "/orderbook")):
            group, interval = "market", 0.08
        else:
            group, interval = "account", 0.35
        delay = self._next.get(group, 0) - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self._next[group] = time.monotonic() + interval

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        payload: dict[str, Any] | None = None,
    ) -> Any:
        if self.read_only and method != "GET":
            raise TradingError("조회 전용 연결에서는 주문 제출·취소를 실행할 수 없습니다.")
        for attempt in range(4):
            self._authenticate()
            self._pace(path)
            headers = {"Authorization": "Bearer " + self._token}
            if self.settings.account_seq:
                headers["X-Tossinvest-Account"] = self.settings.account_seq
            try:
                response = self.client.request(
                    method, BASE_URL + path, headers=headers, params=params, json=payload
                )
            except httpx.HTTPError as exc:
                if method != "GET":
                    raise OrderUncertain("주문 요청 응답을 받지 못했습니다.") from exc
                raise TradingError("토스 서버 연결에 실패했습니다. 새 주문을 보류합니다.") from exc
            if method == "GET" and response.status_code == 401 and attempt == 0:
                self._token = ""
                continue
            if method == "GET" and response.status_code in {429, 502, 503, 504} and attempt < 3:
                try:
                    wait = min(
                        60.0, max(0.5, float(response.headers.get("Retry-After", 2**attempt)))
                    )
                except ValueError:
                    wait = float(2**attempt)
                time.sleep(wait if self.throttle else 0)
                continue
            try:
                body = response.json()
            except ValueError as exc:
                if method != "GET":
                    raise OrderUncertain("주문 응답을 해석하지 못했습니다.") from exc
                raise DataError("토스 응답이 JSON 형식이 아닙니다.") from exc
            if not isinstance(body, dict):
                raise DataError("토스 응답 형식이 올바르지 않습니다.")
            if response.status_code >= 400 or body.get("error"):
                raw = body.get("error")
                code = (
                    raw.get("code", "request-failed") if isinstance(raw, dict) else "request-failed"
                )
                if not isinstance(code, str) or not re.fullmatch(r"[\w.-]{1,100}", code):
                    code = "request-failed"
                raise ApiError(response.status_code, code)
            if "result" not in body or body["result"] is None:
                if method != "GET":
                    raise OrderUncertain("주문 결과 식별자가 없습니다.")
                raise DataError("토스 응답에 결과가 없습니다.")
            return body["result"]
        raise TradingError("토스 요청 재시도 한도를 초과했습니다.")

    @staticmethod
    def _stock(row: dict[str, Any]) -> Stock:
        symbol = str(row["symbol"]).upper()
        if not re.fullmatch(r"[A-Z0-9.\-]{1,20}", symbol):
            raise DataError("미국 종목 심볼 형식이 올바르지 않습니다.")
        kind = row.get("securityType")
        leverage = row.get("leverageFactor")
        normal_leverage = leverage is None or Decimal(str(leverage)) == 1
        ordinary = (
            kind in {"STOCK", "FOREIGN_STOCK", "DEPOSITARY_RECEIPT", "REIT"}
            and row.get("isCommonShare") is True
        )
        etf = (
            kind in {"ETF", "FOREIGN_ETF"} and leverage is not None and Decimal(str(leverage)) == 1
        )
        eligible = bool(
            row.get("market") in US_MARKETS
            and row.get("currency") == "USD"
            and row.get("status") == "ACTIVE"
            and normal_leverage
            and (ordinary or etf)
        )
        return Stock(symbol, str(row.get("name", symbol)), str(row.get("market", "")), eligible)

    def universe(self) -> list[Stock]:
        symbols: set[str] = set()
        for market in US_MARKETS:
            rows = self._request(
                "GET", "/api/v1/stocks/all", params={"market": market, "status": "ACTIVE"}
            )
            symbols.update(str(row["symbol"]).upper() for row in rows)
        result: list[Stock] = []
        ordered = sorted(symbols)
        for offset in range(0, len(ordered), 200):
            rows = self._request(
                "GET",
                "/api/v1/stocks",
                params={"symbols": ",".join(ordered[offset : offset + 200])},
            )
            result.extend(self._stock(row) for row in rows)
        return result

    def stock(self, symbol: str) -> Stock:
        rows = self._request("GET", "/api/v1/stocks", params={"symbols": symbol})
        matching = [self._stock(row) for row in rows if row["symbol"] == symbol]
        if len(matching) != 1:
            raise DataError(f"{symbol}: 종목 정보를 확인하지 못했습니다.")
        return matching[0]

    def calendar(self, day: date) -> Calendar:
        data = self._request("GET", "/api/v1/market-calendar/US", params={"date": str(day)})
        today = data["today"]
        if today["date"] != day.isoformat():
            raise DataError("요청 날짜와 장 운영정보 날짜가 다릅니다.")
        session = today.get("regularMarket")
        start = timestamp(session["startTime"]) if session else None
        end = timestamp(session["endTime"]) if session else None
        if start and end and end <= start:
            raise DataError("정규장 시작·종료 시각이 올바르지 않습니다.")
        return Calendar(day, date.fromisoformat(data["previousBusinessDay"]["date"]), start, end)

    def candles(self, symbol: str) -> list[Candle]:
        data = self._request(
            "GET",
            "/api/v1/candles",
            params={
                "symbol": symbol,
                "interval": "1d",
                "count": 200,
                "adjusted": "true",
            },
        )
        return [
            Candle(
                timestamp(c["timestamp"]).astimezone(EASTERN).date(),
                number(c["closePrice"]),
                number(c["volume"]),
            )
            for c in data["candles"]
            if c["currency"] == "USD"
        ]

    def minutes(self, symbol: str, start: datetime, end: datetime) -> list[Bar]:
        before = end.isoformat()
        seen: set[str] = set()
        bars: dict[datetime, Bar] = {}
        for _ in range(10):
            if before in seen:
                raise DataError("분봉 페이지 커서가 진행되지 않습니다.")
            seen.add(before)
            data = self._request(
                "GET",
                "/api/v1/candles",
                params={
                    "symbol": symbol,
                    "interval": "1m",
                    "count": 200,
                    "before": before,
                    "adjusted": "true",
                },
            )
            rows = data["candles"]
            if not rows:
                break
            oldest: datetime | None = None
            for row in rows:
                at = timestamp(row["timestamp"])
                oldest = min(oldest, at) if oldest else at
                if start < at <= end and row["currency"] == "USD":
                    bars[at] = Bar(
                        at,
                        number(row["openPrice"]),
                        number(row["highPrice"]),
                        number(row["lowPrice"]),
                        number(row["closePrice"]),
                        number(row["volume"]),
                    )
            if oldest is not None and oldest <= start:
                break
            next_before = data.get("nextBefore")
            if not next_before:
                break
            before = str(next_before)
        else:
            raise DataError("정규장 분봉을 끝까지 수집하지 못했습니다.")
        return sorted(bars.values(), key=lambda b: b.end)

    def quotes(self, symbols: list[str]) -> dict[str, Quote]:
        result: dict[str, Quote] = {}
        for offset in range(0, len(symbols), 200):
            rows = self._request(
                "GET",
                "/api/v1/prices",
                params={"symbols": ",".join(symbols[offset : offset + 200])},
            )
            for row in rows:
                symbol = str(row["symbol"])
                result[symbol] = Quote(
                    symbol,
                    number(row["lastPrice"]),
                    timestamp(row["timestamp"]) if row.get("timestamp") else None,
                    str(row["currency"]),
                )
        return result

    def book(self, symbol: str) -> Book:
        data = self._request("GET", "/api/v1/orderbook", params={"symbol": symbol})
        if not data.get("bids") or not data.get("asks"):
            raise DataError(f"{symbol}: 매수·매도 호가가 없습니다.")
        return Book(
            number(data["bids"][0]["price"]),
            number(data["asks"][0]["price"]),
            timestamp(data["timestamp"]) if data.get("timestamp") else None,
            str(data["currency"]),
        )

    def accounts(self) -> list[dict[str, Any]]:
        rows = self._request("GET", "/api/v1/accounts")
        return [
            {
                "accountSeq": r["accountSeq"],
                "accountType": r["accountType"],
                "accountNo": "*******" + str(r["accountNo"])[-4:],
            }
            for r in rows
        ]

    def cash_buying_power(self) -> Decimal:
        self.settings.require_toss()
        power = self._request("GET", "/api/v1/buying-power", params={"currency": "USD"})
        if not isinstance(power, dict) or power.get("currency") != "USD":
            raise DataError("주문 가능 금액 통화가 USD가 아닙니다.")
        return number(power.get("cashBuyingPower"))

    def account(self) -> Account:
        cash = self.cash_buying_power()
        holdings = self._request("GET", "/api/v1/holdings")
        positions: dict[str, Position] = {}
        for row in holdings["items"]:
            if row["marketCountry"] != "US":
                continue
            if row["currency"] != "USD":
                raise DataError("미국 보유종목 통화를 확인하세요.")
            quantity = number(row["quantity"])
            if quantity:
                symbol = str(row["symbol"])
                positions[symbol] = Position(symbol, quantity, number(row["averagePurchasePrice"]))
        return Account(cash, positions)

    def commission(self) -> Decimal:
        rows = self._request("GET", "/api/v1/commissions")
        rates = {number(row["commissionRate"]) for row in rows if row["marketCountry"] == "US"}
        if len(rates) != 1:
            raise DataError("미국 주식 수수료율을 확정하지 못했습니다.")
        return next(iter(rates))

    def sellable(self, symbol: str) -> Decimal:
        data = self._request("GET", "/api/v1/sellable-quantity", params={"symbol": symbol})
        return number(data["sellableQuantity"])

    @staticmethod
    def _order(row: dict[str, Any]) -> OrderState:
        if row["currency"] != "USD":
            raise DataError("미국 달러 주문이 아닙니다.")
        execution = row["execution"]
        return OrderState(
            str(row["orderId"]),
            str(row["symbol"]),
            str(row["side"]),
            number(row["quantity"]),
            number(row["price"]) if row.get("price") else None,
            str(row["status"]),
            number(execution["filledQuantity"]),
            number(execution["averageFilledPrice"])
            if execution.get("averageFilledPrice")
            else None,
            timestamp(row["orderedAt"]),
            number(execution["filledAmount"])
            if execution.get("filledAmount") is not None
            else None,
            number(execution["commission"]) if execution.get("commission") is not None else None,
            number(execution["tax"]) if execution.get("tax") is not None else None,
        )

    def open_orders(self) -> list[OrderState]:
        result: list[OrderState] = []
        cursor = None
        seen: set[str] = set()
        for _ in range(100):
            params: dict[str, Any] = {"status": "OPEN", "limit": 100}
            if cursor:
                params["cursor"] = cursor
            page = self._request("GET", "/api/v1/orders", params=params)
            for row in page["orders"]:
                if row["currency"] == "USD":
                    state = self._order(row)
                    if not state.terminal and state.status not in OPERATION_FAILURE_STATUSES:
                        result.append(state)
            if not page.get("hasNext"):
                return result
            cursor = page.get("nextCursor")
            if not cursor or cursor in seen:
                raise DataError("주문 목록 페이지를 완전히 조회하지 못했습니다.")
            seen.add(cursor)
        raise DataError("미체결 주문 조회 페이지 한도를 초과했습니다.")

    def place(self, order: OrderRequest) -> str:
        self.settings.require_toss()
        data = self._request(
            "POST",
            "/api/v1/orders",
            payload={
                "clientOrderId": order.client_id,
                "symbol": order.symbol,
                "side": order.side,
                "orderType": "LIMIT",
                "timeInForce": "DAY",
                "quantity": str(order.quantity),
                "price": str(order.price),
            },
        )
        order_id = data.get("orderId")
        if not isinstance(order_id, str) or not order_id:
            raise OrderUncertain("주문 응답에 유효한 orderId가 없습니다.")
        return order_id

    def order(self, order_id: str) -> OrderState:
        return self._order(self._request("GET", "/api/v1/orders/" + self._order_id(order_id)))

    def cancel(self, order_id: str) -> str:
        data = self._request(
            "POST", "/api/v1/orders/" + self._order_id(order_id) + "/cancel", payload={}
        )
        return str(data["orderId"])

    @staticmethod
    def _order_id(value: str) -> str:
        if not value or len(value) > 2048 or any(ord(c) < 32 for c in value):
            raise TradingError("주문 식별자 형식을 확인하세요.")
        return quote(value, safe="")

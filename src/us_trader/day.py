from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, timedelta
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal
from typing import Any

from .domain import (
    EASTERN,
    Account,
    ApiError,
    Bar,
    Calendar,
    Candidate,
    DataError,
    Intraday,
    Market,
    Quote,
    number,
    timestamp,
)
from .store import Store

ENTRY_SIGNAL_SECONDS = 360


class DayRules:
    def __init__(self, market: Market, store: Store) -> None:
        self.market, self.store = market, store

    def plans(self) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = self.store.get("day_plans") or {}
        return result

    def enrich(
        self, candidates: list[Candidate], account: Account, calendar: Calendar, now: datetime
    ) -> list[Candidate]:
        if calendar.start is None or calendar.end is None:
            return []
        result: list[Candidate] = []
        for candidate in candidates:
            symbol = candidate.stock.symbol
            if now >= calendar.end - timedelta(minutes=30) and symbol not in account.positions:
                continue
            try:
                bars = self.market.minutes(symbol, calendar.start, min(now, calendar.end))
                context = self._context(bars, calendar.start, min(now, calendar.end))
            except (DataError, ApiError) as exc:
                if isinstance(exc, ApiError) and exc.status not in {400, 404, 422}:
                    raise
                self.store.event("intraday_data_unavailable", symbol=symbol)
                context = None
            fresh_signal = bool(
                context
                and context.trigger_at
                and 0 <= (now - context.trigger_at).total_seconds() <= ENTRY_SIGNAL_SECONDS
            )
            if symbol in account.positions or fresh_signal:
                result.append(replace(candidate, intraday=context))
        return result

    @staticmethod
    def _context(minutes: list[Bar], start: datetime, now: datetime) -> Intraday | None:
        count5 = int((now - start).total_seconds() // 300)
        if count5 < 4:
            return None
        by_end: dict[datetime, Bar] = {}
        for bar in minutes:
            if not start < bar.end <= now:
                continue
            seconds = (bar.end - start).total_seconds()
            if seconds % 60 != 0:
                raise DataError("분봉 종료시각이 1분 간격에 맞지 않습니다.")
            for value in (bar.open, bar.high, bar.low, bar.close, bar.volume):
                number(value)
            if not (
                0 < bar.low <= min(bar.open, bar.close) <= max(bar.open, bar.close) <= bar.high
            ):
                raise DataError("분봉 OHLC 범위가 올바르지 않습니다.")
            by_end[bar.end] = bar
        five: list[Bar] = []
        for index in range(count5):
            expected = [start + timedelta(minutes=index * 5 + i) for i in range(1, 6)]
            if any(at not in by_end for at in expected):
                return None
            group = [by_end[at] for at in expected]
            five.append(
                Bar(
                    expected[-1],
                    group[0].open,
                    max(b.high for b in group),
                    min(b.low for b in group),
                    group[-1].close,
                    sum((b.volume for b in group), Decimal(0)),
                )
            )
        high = max(b.high for b in five[:3])
        low = min(b.low for b in five[:3])
        trigger = next((b.end for b in five[3:] if b.close > high), None)
        return Intraday(five[-1].end, high, low, five[-1].close, trigger, len(five))

    def entry_plan(
        self, candidate: Candidate, price: Decimal, calendar: Calendar, now: datetime
    ) -> dict[str, Any]:
        signal = candidate.intraday
        if (
            calendar.start is None
            or calendar.end is None
            or now < calendar.start + timedelta(minutes=20)
            or now >= calendar.end - timedelta(minutes=30)
        ):
            raise DataError("단타 신규 진입 시간이 아닙니다.")
        if (
            signal is None
            or signal.trigger_at is None
            or not 0 <= (now - signal.trigger_at).total_seconds() <= ENTRY_SIGNAL_SECONDS
        ):
            raise DataError("완료된 5분봉의 새 개장범위 돌파가 없습니다.")
        if price <= signal.opening_high:
            raise DataError("현재 가격이 개장범위 돌파 가격 아래입니다.")
        for intent in self.store.history():
            if (
                intent["symbol"] == candidate.stock.symbol
                and intent["side"] == "BUY"
                and ":day:" in intent["cycle"]
                and intent["status"] not in {"REJECTED", "NOT_SUBMITTED"}
                and timestamp(intent["created_at"]).astimezone(EASTERN).date() == calendar.day
            ):
                raise DataError("같은 종목의 단타 진입은 거래일당 한 번입니다.")
        tick = Decimal("0.01") if price >= 1 else Decimal("0.0001")
        stop = ((signal.opening_high + signal.opening_low) / 2).quantize(tick, rounding=ROUND_DOWN)
        risk = price - stop
        if stop <= 0 or risk <= 0 or risk < price * Decimal("0.0005"):
            raise DataError("단타 청산 기준이 현재 진입 가격에 너무 가깝거나 올바르지 않습니다.")
        target = (price + 2 * risk).quantize(tick, rounding=ROUND_HALF_UP)
        return {
            "day": str(calendar.day),
            "entry_limit": str(price),
            "stop": str(stop),
            "target": str(target),
            "trigger_at": signal.trigger_at.isoformat(),
            "flat_by": (calendar.end - timedelta(minutes=5)).isoformat(),
        }

    def remember(self, symbol: str, plan: dict[str, Any], intent_id: str) -> None:
        plans = self.plans()
        plans[symbol] = {**plan, "intent_id": intent_id}
        self.store.put("day_plans", plans)

    def signal_check(
        self, candidate: Candidate, last: Decimal | None, ask: Decimal | None,
        calendar: Calendar, at: datetime,
    ) -> dict[str, Any]:
        signal = candidate.intraday
        trigger = signal.trigger_at if signal else None
        age = (at - trigger).total_seconds() if trigger else None
        above = bool(signal and last is not None and last > signal.opening_high)
        reason = None
        if not ask:
            reason = "유효한 현재가·호가 없음"
        elif not above:
            reason = "개장범위 고점 위의 현재가 미확인"
        else:
            try:
                self.entry_plan(candidate, ask, calendar, at)
            except DataError as exc:
                reason = str(exc)
        return {
            "age_seconds": round(age, 3) if age is not None else None,
            "valid_for_seconds": ENTRY_SIGNAL_SECONDS,
            "is_fresh": age is not None and 0 <= age <= ENTRY_SIGNAL_SECONDS,
            "current_price_above_opening_high": above,
            "buy_eligible": reason is None,
            "reason": reason,
        }

    def exits(
        self, account: Account, quotes: dict[str, Quote], calendar: Calendar, now: datetime
    ) -> dict[str, str]:
        result: dict[str, str] = {}
        plans = self.plans()
        for symbol in account.positions:
            plan = plans.get(symbol)
            if plan is None:
                raise DataError(f"{symbol}: 단타 진입 기록이 없는 보유종목입니다. 직접 확인하세요.")
            if date.fromisoformat(plan["day"]) < calendar.day:
                result[symbol] = "전 거래일 단타 잔여 수량 정리"
            elif calendar.end and now >= calendar.end - timedelta(minutes=5):
                result[symbol] = "정규장 마감 전 단타 청산"
            elif quotes[symbol].price <= number(plan["stop"]):
                result[symbol] = "단타 청산 기준 도달"
            elif quotes[symbol].price >= number(plan["target"]):
                result[symbol] = "단타 목표 도달"
        return result

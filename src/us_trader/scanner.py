from __future__ import annotations

import logging
from dataclasses import asdict
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from .domain import ApiError, Calendar, Candidate, Candle, DataError, Market, Stock, number
from .store import Store


def candidate_from_data(row: dict[str, Any]) -> Candidate:
    return Candidate(
        Stock(**row["stock"]),
        date.fromisoformat(row["as_of"]),
        Decimal(row["close"]),
        Decimal(row["sma20"]),
        Decimal(row["sma60"]),
        Decimal(row["return20"]),
        Decimal(row["return60"]),
        Decimal(row["volume20"]),
        Decimal(row["dollar_volume20"]),
        closing_high20=Decimal(row["closing_high20"])
        if row.get("closing_high20") is not None
        else None,
        setups=tuple(row.get("setups", [])),
    )


class Scanner:
    def __init__(self, market: Market, store: Store, count: int) -> None:
        self.market, self.store, self.count = market, store, count

    def prepare(
        self,
        calendar: Calendar,
        now: datetime,
        held: set[str] | None = None,
        max_entry_price: Decimal | None = None,
    ) -> list[Candidate]:
        cutoff = calendar.completed_day(now)
        key = "candidates:v2:" + cutoff.isoformat()
        universe_key = "universe:" + calendar.day.isoformat()
        raw = self.store.get(universe_key)
        if raw is None:
            stocks = self.market.universe()
            self.store.put(universe_key, [asdict(s) for s in stocks])
        else:
            stocks = [Stock(**r) for r in raw]
        held = held or set()
        cached = self.store.get(key)
        by_symbol: dict[str, Candidate] = {}
        if cached is not None:
            by_symbol = {r["stock"]["symbol"]: candidate_from_data(r) for r in cached}
        if cached is None:
            for index, stock in enumerate(stocks):
                if not stock.eligible:
                    continue
                candidate = self._one(stock, cutoff)
                if candidate:
                    by_symbol[stock.symbol] = candidate
                if index % 100 == 0:
                    logging.getLogger(__name__).info("일봉 수집: %s / %s 종목", index, len(stocks))
                    self.store.event("scan_progress", completed=index, total=len(stocks))
            self.store.put(key, [asdict(c) for c in by_symbol.values()])
        for symbol in held - by_symbol.keys():
            held_stock = next((s for s in stocks if s.symbol == symbol and s.eligible), None)
            if held_stock is None:
                raise DataError(f"{symbol}: 보유 종목의 거래 가능 여부를 확인할 수 없습니다.")
            candidate = self._one(held_stock, cutoff)
            if candidate is None:
                raise DataError(f"{symbol}: 보유 종목의 최신 완료 일봉이 부족합니다.")
            by_symbol[symbol] = candidate
        ranked = sorted(by_symbol.values(), key=lambda c: c.dollar_volume20, reverse=True)
        if max_entry_price is not None:
            ranked = [c for c in ranked if c.close <= max_entry_price]
        selected = {c.stock.symbol: c for c in ranked[: self.count]}
        selected.update({s: by_symbol[s] for s in held})
        result = list(selected.values())
        self.store.event(
            "scan",
            cutoff=cutoff,
            universe=len(stocks),
            eligible=len(by_symbol),
            selected=[c.stock.symbol for c in result],
        )
        return result

    def _one(self, stock: Stock, cutoff: date) -> Candidate | None:
        cache_key = f"candles:latest:{stock.symbol}"
        raw = self.store.get(cache_key)
        if raw is None or raw["cutoff"] != str(cutoff):
            try:
                candles = self.market.candles(stock.symbol)
            except ApiError as exc:
                if exc.status in {400, 404, 422}:
                    self.store.event("symbol_data_unavailable", symbol=stock.symbol, code=exc.code)
                    return None
                raise
            self.store.put(
                cache_key,
                {
                    "cutoff": str(cutoff),
                    "candles": [
                        {"day": c.day.isoformat(), "close": str(c.close), "volume": str(c.volume)}
                        for c in candles
                    ],
                },
            )
        else:
            candles = [
                Candle(date.fromisoformat(r["day"]), number(r["close"]), number(r["volume"]))
                for r in raw["candles"]
            ]
        completed = sorted(
            {c.day: c for c in candles if c.day <= cutoff}.values(), key=lambda c: c.day
        )
        if len(completed) < 61 or completed[-1].day != cutoff:
            return None
        if any(c.close <= 0 or c.volume < 0 for c in completed):
            return None
        last = completed[-1]
        tail20, tail60 = completed[-20:], completed[-60:]
        sma20 = sum((c.close for c in tail20), Decimal(0)) / 20
        previous_sma20 = sum((c.close for c in completed[-21:-1]), Decimal(0)) / 20
        closing_high20 = max(c.close for c in completed[-21:-1])
        setups: list[str] = []
        if last.close > closing_high20:
            setups.append("breakout_20d")
        if completed[-2].close < previous_sma20 and last.close > sma20:
            setups.append("reclaim_ma20")
        if sum((c.volume for c in tail20), Decimal(0)) <= 0:
            return None
        return Candidate(
            stock,
            cutoff,
            last.close,
            sma20,
            sum((c.close for c in tail60), Decimal(0)) / 60,
            last.close / completed[-21].close - 1,
            last.close / completed[-61].close - 1,
            sum((c.volume for c in tail20), Decimal(0)) / 20,
            sum((c.close * c.volume for c in tail20), Decimal(0)) / 20,
            closing_high20=closing_high20,
            setups=tuple(setups),
        )

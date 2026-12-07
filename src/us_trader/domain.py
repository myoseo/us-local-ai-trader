from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from typing import Literal, Protocol
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

D = Decimal
UTC_ZONE = ZoneInfo("UTC")
EASTERN = ZoneInfo("America/New_York")
KOREA = ZoneInfo("Asia/Seoul")
Clock = Callable[[], datetime]
TERMINAL_ORDER_STATUSES = frozenset({"FILLED", "CANCELED", "REJECTED", "REPLACED"})
ACTIVE_ORDER_STATUSES = frozenset(
    {"PENDING", "PENDING_CANCEL", "PENDING_REPLACE", "PARTIAL_FILLED"}
)
OPERATION_FAILURE_STATUSES = frozenset({"CANCEL_REJECTED", "REPLACE_REJECTED"})


class TradingError(Exception):
    """사용자에게 그대로 표시할 수 있는 오류."""


class DataError(TradingError):
    pass


class DecisionDeadline(TradingError):
    pass


class OrderUncertain(TradingError):
    pass


class NotSubmitted(TradingError):
    """실제 주문 전송 이전에 중단된 것이 확실한 실패."""


class ApiError(TradingError):
    def __init__(self, status: int, code: str) -> None:
        self.status = status
        self.code = code
        super().__init__(f"토스 API 오류: HTTP {status}, {code}")


def number(value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        raise DataError("숫자 형식이 올바르지 않습니다.")
    try:
        result = D(str(value))
    except ArithmeticError as exc:
        raise DataError("숫자 형식이 올바르지 않습니다.") from exc
    if not result.is_finite() or result < 0:
        raise DataError("음수 또는 유효하지 않은 수치입니다.")
    return result


def timestamp(value: object) -> datetime:
    if not isinstance(value, str):
        raise DataError("시세·장 시간의 기준시각이 없습니다.")
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise DataError("기준시각 형식이 올바르지 않습니다.") from exc
    if result.tzinfo is None:
        raise DataError("시간대가 없는 기준시각입니다.")
    return result


@dataclass(frozen=True)
class Stock:
    symbol: str
    name: str
    market: str
    eligible: bool


@dataclass(frozen=True)
class Candle:
    day: date
    close: Decimal
    volume: Decimal


@dataclass(frozen=True)
class Bar:
    end: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal


@dataclass(frozen=True)
class Intraday:
    as_of: datetime
    opening_high: Decimal
    opening_low: Decimal
    last_close: Decimal
    trigger_at: datetime | None
    bars5: int


@dataclass(frozen=True)
class Quote:
    symbol: str
    price: Decimal
    at: datetime | None
    currency: str = "USD"


@dataclass(frozen=True)
class Book:
    bid: Decimal
    ask: Decimal
    at: datetime | None
    currency: str = "USD"


@dataclass(frozen=True)
class Calendar:
    day: date
    previous: date
    start: datetime | None
    end: datetime | None

    def is_open(self, now: datetime, close_buffer: int = 60) -> bool:
        return bool(
            self.start
            and self.end
            and self.start <= now
            and (self.end - now).total_seconds() > close_buffer
        )

    def completed_day(self, now: datetime) -> date:
        return self.day if self.end and now >= self.end else self.previous


@dataclass(frozen=True)
class Position:
    symbol: str
    quantity: Decimal
    average: Decimal


@dataclass(frozen=True)
class Account:
    cash: Decimal
    positions: dict[str, Position]


@dataclass(frozen=True)
class Candidate:
    stock: Stock
    as_of: date
    close: Decimal
    sma20: Decimal
    sma60: Decimal
    return20: Decimal
    return60: Decimal
    volume20: Decimal
    dollar_volume20: Decimal
    current_price: Decimal | None = None
    current_at: datetime | None = None
    closing_high20: Decimal | None = None
    setups: tuple[str, ...] = ()
    intraday: Intraday | None = None


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    symbol: str = Field(pattern=r"^[A-Z0-9.\-]{1,20}$")
    action: Literal["buy", "sell", "hold"]
    fraction: float = Field(
        strict=True, ge=0, le=1, description="매수: 가용현금 비중, 매도: 보유수량 비중"
    )
    reason: str = Field(min_length=1, max_length=600)


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    proposals: list[Proposal] = Field(max_length=100)
    _cash_basis: Decimal | None = PrivateAttr(default=None)


@dataclass(frozen=True)
class OrderRequest:
    client_id: str
    symbol: str
    side: Literal["BUY", "SELL"]
    quantity: int
    price: Decimal


@dataclass(frozen=True)
class OrderState:
    order_id: str
    symbol: str
    side: str
    quantity: Decimal
    price: Decimal | None
    status: str
    filled: Decimal
    average: Decimal | None
    at: datetime
    filled_amount: Decimal | None = None
    commission: Decimal | None = None
    tax: Decimal | None = None

    @property
    def terminal(self) -> bool:
        return self.status in TERMINAL_ORDER_STATUSES


@dataclass
class CycleReport:
    status: str
    submitted: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)


class Market(Protocol):
    def calendar(self, day: date) -> Calendar: ...
    def universe(self) -> list[Stock]: ...
    def stock(self, symbol: str) -> Stock: ...
    def candles(self, symbol: str) -> list[Candle]: ...
    def minutes(self, symbol: str, start: datetime, end: datetime) -> list[Bar]: ...
    def quotes(self, symbols: list[str]) -> dict[str, Quote]: ...
    def book(self, symbol: str) -> Book: ...


class Broker(Protocol):
    identity: str

    def account(self) -> Account: ...
    def open_orders(self) -> list[OrderState]: ...
    def commission(self) -> Decimal: ...
    def sellable(self, symbol: str) -> Decimal: ...
    def place(self, order: OrderRequest) -> str:
        """전송 전 중단은 NotSubmitted, 전송 이후 불명확함은 OrderUncertain으로 구별한다."""
        ...

    def order(self, order_id: str) -> OrderState: ...
    def cancel(self, order_id: str) -> str: ...


class Advisor(Protocol):
    def propose(
        self, candidates: list[Candidate], account: Account, *, deadline: datetime | None = None
    ) -> Plan: ...

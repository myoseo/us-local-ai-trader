from __future__ import annotations

import csv
import json
import sqlite3
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from .domain import (
    TERMINAL_ORDER_STATUSES,
    DataError,
    OrderRequest,
    OrderState,
    Position,
    TradingError,
    number,
)

FINAL_INTENT_STATUSES = TERMINAL_ORDER_STATUSES | {"NOT_SUBMITTED"}


def encode(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, default=str, allow_nan=False)


@contextmanager
def file_lock(path: Path) -> Iterator[None]:
    """Hold the same nonblocking lock used by the trading runner."""
    handle = path.open("a+b")
    locked = False
    try:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except OSError as exc:
            raise TradingError("다른 프로그램이 실행 중입니다. 중복 실행을 중지하세요.") from exc
        yield
    finally:
        if locked:
            handle.seek(0)
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()


class Store:
    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(root / "state.sqlite3", timeout=5)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            PRAGMA journal_mode=DELETE;
            PRAGMA synchronous=FULL;
            CREATE TABLE IF NOT EXISTS kv(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS intents(
              id TEXT PRIMARY KEY, cycle TEXT NOT NULL, symbol TEXT NOT NULL, side TEXT NOT NULL,
              quantity INTEGER NOT NULL, price TEXT NOT NULL, status TEXT NOT NULL,
              order_id TEXT, filled TEXT NOT NULL DEFAULT '0', average TEXT,
              created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
              UNIQUE(cycle,symbol));
        """)
        columns = {row["name"] for row in self.db.execute("PRAGMA table_info(intents)")}
        for column in ("fee_rate", "filled_amount", "commission", "tax"):
            if column not in columns:
                with self.db:
                    self.db.execute(f"ALTER TABLE intents ADD COLUMN {column} TEXT")

    def close(self) -> None:
        self.db.close()

    @contextmanager
    def exclusive(self, name: str = "trader.lock") -> Iterator[None]:
        if name not in {"trader.lock", "run.lock"}:
            raise TradingError("알 수 없는 실행 잠금 이름입니다.")
        with file_lock(self.root.parent / name):
            yield

    def get(self, key: str) -> Any:
        row = self.db.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        return json.loads(row["value"]) if row else None

    def put(self, key: str, value: object) -> None:
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO kv VALUES(?,?)", (key, encode(value)))

    def put_many(self, values: dict[str, object]) -> None:
        with self.db:
            self.db.executemany(
                "INSERT OR REPLACE INTO kv VALUES(?,?)", [(k, encode(v)) for k, v in values.items()]
            )

    def bind(self, identity: str) -> None:
        previous = self.get("identity")
        if previous is not None and previous != identity:
            raise TradingError(
                "저장소에 연결된 계좌와 설정 계좌가 다릅니다. 별도 데이터 폴더를 쓰세요."
            )
        self.put("identity", identity)

    def event(self, event: str, **details: object) -> None:
        with (self.root / "events.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(
                encode({"at": datetime.now().astimezone().isoformat(), "event": event, **details})
                + "\n"
            )

    def history(self) -> list[dict[str, Any]]:
        rows = self.db.execute("SELECT * FROM intents ORDER BY rowid").fetchall()
        return [dict(row) for row in rows]

    def unresolved(self) -> bool:
        return bool(
            self.db.execute(
                "SELECT 1 FROM intents WHERE status IN ('PREPARED','UNKNOWN') LIMIT 1"
            ).fetchone()
        )

    def prepare(
        self, cycle: str, request: OrderRequest, now: datetime, *, fee_rate: Decimal | None = None
    ) -> bool:
        try:
            with self.db:
                self.db.execute(
                    "INSERT INTO intents(id,cycle,symbol,side,quantity,price,status,created_at,"
                    "updated_at,fee_rate) VALUES(?,?,?,?,?,?,'PREPARED',?,?,?)",
                    (
                        request.client_id,
                        cycle,
                        request.symbol,
                        request.side,
                        request.quantity,
                        str(request.price),
                        now.isoformat(),
                        now.isoformat(),
                        str(fee_rate) if fee_rate is not None else None,
                    ),
                )
            return True
        except sqlite3.IntegrityError:
            return False

    def mark(self, intent_id: str, status: str, now: datetime, order_id: str | None = None) -> None:
        with self.db:
            self.db.execute(
                "UPDATE intents SET status=?,order_id=COALESCE(?,order_id),updated_at=? WHERE id=?",
                (status, order_id, now.isoformat(), intent_id),
            )

    def baseline(self, positions: dict[str, Position], *, adopt: bool = False) -> None:
        if self.get("positions") is None or adopt:
            if adopt and self.unresolved():
                raise TradingError(
                    "미확인 주문부터 해결해야 계좌 상태를 다시 기준으로 삼을 수 있습니다."
                )
            self.put("positions", {s: str(p.quantity) for s, p in positions.items() if p.quantity})

    def apply_order(self, intent: dict[str, Any], state: OrderState, now: datetime) -> None:
        if state.order_id != intent["order_id"]:
            raise DataError("조회된 주문 식별자가 저장된 주문과 다릅니다.")
        filled_before = number(intent["filled"])
        if state.filled < filled_before or state.filled > Decimal(intent["quantity"]):
            raise DataError("주문 누적 체결 수량이 기록과 다릅니다.")
        if state.symbol != intent["symbol"] or state.side != intent["side"]:
            raise DataError("증권사 주문과 저장된 주문 의도가 다릅니다.")
        if state.quantity != Decimal(intent["quantity"]):
            raise DataError("증권사 주문 수량이 저장된 주문과 다릅니다.")
        expected = self.get("positions") or {}
        old = number(expected.get(state.symbol, "0"))
        delta = state.filled - filled_before
        updated = old + delta if state.side == "BUY" else old - delta
        if updated < 0:
            raise DataError("매도 체결 수량이 기록된 보유 수량을 넘습니다.")
        if updated:
            expected[state.symbol] = str(updated)
        else:
            expected.pop(state.symbol, None)
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO kv VALUES('positions',?)", (encode(expected),))
            self.db.execute(
                "UPDATE intents SET status=?,filled=?,average=?,updated_at=?,filled_amount=?,"
                "commission=?,tax=? WHERE id=?",
                (
                    state.status,
                    str(state.filled),
                    str(state.average) if state.average is not None else None,
                    now.isoformat(),
                    str(state.filled_amount) if state.filled_amount is not None else None,
                    str(state.commission) if state.commission is not None else None,
                    str(state.tax) if state.tax is not None else None,
                    intent["id"],
                ),
            )

    def matches(self, positions: dict[str, Position]) -> bool:
        expected = {s: number(q) for s, q in (self.get("positions") or {}).items() if number(q)}
        actual = {s: p.quantity for s, p in positions.items() if p.quantity}
        return expected == actual

    def export(self) -> None:
        fields = [
            "id",
            "symbol",
            "side",
            "quantity",
            "price",
            "status",
            "order_id",
            "filled",
            "average",
            "filled_amount",
            "commission",
            "tax",
            "updated_at",
        ]
        temporary = self.root / "trades.csv.tmp"
        with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self.history())
        temporary.replace(self.root / "trades.csv")

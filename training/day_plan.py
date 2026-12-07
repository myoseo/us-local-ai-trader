"""Point-in-time inputs and checks for the intraday Plan training experiment."""

from __future__ import annotations

import json
import re
from collections import Counter
from copy import deepcopy
from datetime import datetime
from decimal import Decimal
from typing import Any

from us_trader.day import ENTRY_SIGNAL_SECONDS

GUIDANCE = (
    "\nFor an intraday BUY, entry_signal_check.buy_eligible must be true. "
    "Treat rank and evidence as earlier observations. Give one short Korean sentence "
    "per proposal using only the decisive condition and its numbers."
)


def checked_request(request: dict[str, Any], requested_at: datetime) -> dict[str, Any]:
    result = deepcopy(request)
    payload = json.loads(result["messages"][1]["content"])
    for candidate in payload["current_data"]["candidates"]:
        signal = candidate.get("intraday") or {}
        trigger = signal.get("trigger_at")
        age = (requested_at - datetime.fromisoformat(trigger)).total_seconds() if trigger else None
        fresh = age is not None and 0 <= age <= ENTRY_SIGNAL_SECONDS
        price = candidate.get("current_price")
        high = signal.get("opening_high")
        above = price is not None and high is not None and Decimal(price) > Decimal(high)
        candidate["entry_signal_check"] = {
            "age_seconds": round(age, 3) if age is not None else None,
            "valid_for_seconds": ENTRY_SIGNAL_SECONDS,
            "is_fresh": fresh,
            "current_price_above_opening_high": above,
            "buy_eligible": fresh and above,
        }
    result["messages"][0]["content"] += GUIDANCE
    result["messages"][1]["content"] = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return result


def concise_request(request: dict[str, Any], requested_at: datetime) -> dict[str, Any]:
    result = checked_request(request, requested_at)
    payload = json.loads(result["messages"][1]["content"])
    payload["current_data"]["entry_evaluated_at"] = requested_at.isoformat()
    for candidate in payload["current_data"]["candidates"]:
        candidate.pop("evidence", None)
    result["format"]["$defs"]["Proposal"]["properties"]["reason"]["maxLength"] = 120
    result["messages"][0]["content"] += (
        "\nUse entry_signal_check and raw numbers before the earlier rank. "
        "Write at most 120 characters of Korean for each reason. "
        "Explain the failed condition when buy_eligible is false. "
        "When it is true, buying is optional; explain the reason for waiting. "
        "Do not list or repeat input numbers."
    )
    result["messages"][1]["content"] = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return result


def checks(answer: dict[str, Any], annotated_request: dict[str, Any]) -> dict[str, Any]:
    data = json.loads(annotated_request["messages"][1]["content"])["current_data"]
    by_symbol = {c["symbol"]: c["entry_signal_check"] for c in data["candidates"]}
    proposals = answer["proposals"]
    return {
        "ineligible_buys": [
            p["symbol"]
            for p in proposals
            if p["action"] == "buy" and p["fraction"] > 0 and not by_symbol[p["symbol"]]["buy_eligible"]
        ],
        "reason_chars": {p["symbol"]: len(p["reason"]) for p in proposals},
        "repeated_number_reasons": [
            p["symbol"]
            for p in proposals
            if max(Counter(re.findall(r"\d+(?:\.\d+)?", p["reason"])).values(), default=0) >= 3
        ],
    }

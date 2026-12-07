import json
from datetime import timedelta

import httpx
import pytest
from test_cycle import NOW
from test_day_cycle import DayMarket, day_trader
from test_decision_memory import write_review

from us_trader.config import Settings
from us_trader.decision_memory import DecisionMemory
from us_trader.domain import Stock
from us_trader.ollama import Ollama


class TeslaMarket(DayMarket):
    def universe(self):
        return [Stock("TSLA", "Tesla", "NASDAQ", True)]


def seed_historical_feedback(tmp_path):
    memory = DecisionMemory(tmp_path)
    for index, symbol in enumerate(["TSLA", "ORCL", "AMZN"]):
        record = {
            "record_id": f"{symbol}-{index:032x}",
            "symbol": symbol,
            "trading_style": "day",
            "mode": "paper",
            "recorded_at": (NOW - timedelta(days=1)).isoformat(),
            "finished_at": (NOW - timedelta(days=1) + timedelta(seconds=1)).isoformat(),
            "analysis_status": "ok",
        }
        memory.save(f"history_{record['record_id']}.json", record)
        path = write_review(
            tmp_path, record,
            reviewed_at=(NOW - timedelta(hours=1)).isoformat(),
            lesson=f"{symbol} 사례에서는 입력 시점의 가격과 완료 일봉 날짜를 확인한다.",
        )
        memory.import_feedback(path, NOW)


def test_wrong_historical_symbols_are_rejected_then_regenerated_for_current_tesla(tmp_path):
    seed_historical_feedback(tmp_path)
    market = TeslaMarket()
    ranking_calls = []

    def handler(request):
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "fixture"})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:8b"}]})
        if request.url.path == "/api/show":
            return httpx.Response(200, json={})
        body = json.loads(request.content)
        data = json.loads(body["messages"][1]["content"])
        assert len(data["review_feedback"]) == 3
        assert data["allowed_symbols"] == ["TSLA"]
        item_type = "Score" if "scores" in body["format"]["properties"] else "Proposal"
        assert body["format"]["$defs"][item_type]["properties"]["symbol"]["enum"] == ["TSLA"]
        if "scores" in body["format"]["properties"]:
            assert body["format"]["properties"]["scores"]["minItems"] == 1
            assert body["format"]["properties"]["scores"]["maxItems"] == 1
            ranking_calls.append(body)
            symbols = ["TSLA", "ORCL", "AMZN"] if len(ranking_calls) == 1 else ["TSLA"]
            result = {
                "scores": [{"symbol": s, "score": 0.5, "reason": "수치 확인"} for s in symbols]
            }
        else:
            assert [c["symbol"] for c in data["current_data"]["candidates"]] == ["TSLA"]
            result = {
                "proposals": [{"symbol": "TSLA", "action": "hold", "fraction": 0, "reason": "확인"}]
            }
        return httpx.Response(200, json={"message": {"content": json.dumps(result)}})

    ai = Ollama(
        Settings(data_dir=tmp_path, trading_style="day"),
        clock=lambda: market.now,
        client=httpx.Client(
            base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(handler)
        ),
    )
    trader, broker, _, _ = day_trader(tmp_path, market=market, advisor=ai)
    try:
        report = trader.cycle()
        assert report.status == "ok", report.skipped
        assert len(ranking_calls) == 2
        path = next((tmp_path / "판단기록").glob("20*_TSLA-*.json"))
        record = json.loads(path.read_text(encoding="utf-8"))
        assert record["analysis_status"] == "ok"
        assert record["requests"][0]["validation"] == "symbol_mismatch"
        assert record["requests"][1]["validation"] == "schema_valid"
        assert record["feedback_used"] and record["judgment"]["symbol"] == "TSLA"
        assert broker.calls == []
    finally:
        ai.close()
        trader.store.close()


@pytest.mark.parametrize(
    "stage,returned,field",
    [
        ("Ranking", [], "missing"),
        ("Ranking", ["TSLA", "TSLA"], "duplicates"),
        ("Ranking", ["TSLA", "ORCL", "AMZN"], "unexpected"),
        ("Plan", ["TSLA", "TSLA"], "duplicates"),
        ("Plan", ["ORCL"], "unexpected"),
    ],
)
def test_persistent_symbol_mismatch_stops_after_one_retry_without_orders(
    tmp_path, stage, returned, field
):
    market = TeslaMarket()
    calls = []

    def handler(request):
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "fixture"})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:8b"}]})
        if request.url.path == "/api/show":
            return httpx.Response(200, json={})
        body = json.loads(request.content)
        current_stage = "Ranking" if "scores" in body["format"]["properties"] else "Plan"
        calls.append(current_stage)
        symbols = returned if current_stage == stage else ["TSLA"]
        result = (
            {"scores": [{"symbol": s, "score": 0.5, "reason": "확인"} for s in symbols]}
            if current_stage == "Ranking"
            else {
                "proposals": [
                    {"symbol": s, "action": "buy", "fraction": 0.5, "reason": "확인"}
                    for s in symbols
                ]
            }
        )
        return httpx.Response(200, json={"message": {"content": json.dumps(result)}})

    ai = Ollama(
        Settings(data_dir=tmp_path, trading_style="day"),
        clock=lambda: market.now,
        client=httpx.Client(
            base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(handler)
        ),
    )
    trader, broker, _, _ = day_trader(tmp_path, market=market, advisor=ai)
    try:
        assert trader.cycle().status == "blocked"
        assert calls.count(stage) == 2
        path = next((tmp_path / "판단기록").glob("*.json"))
        record = json.loads(path.read_text(encoding="utf-8"))
        bad = [t for t in record["requests"] if t["stage"] == stage]
        assert all(t["validation"] == "symbol_mismatch" for t in bad)
        assert all(t["symbol_validation"][field] for t in bad)
        assert record["judgment"] is None
        assert broker.calls == []
    finally:
        ai.close()
        trader.store.close()


def test_symbol_retry_uses_remaining_deadline_and_cannot_submit_late_result(tmp_path):
    market = TeslaMarket()
    chats = []

    def handler(request):
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "fixture"})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:8b"}]})
        if request.url.path == "/api/show":
            return httpx.Response(200, json={})
        chats.append(request)
        if len(chats) == 1:
            market.now += timedelta(seconds=9)
            symbols = ["TSLA", "ORCL", "AMZN"]
        else:
            assert request.extensions["timeout"]["read"] == 1
            market.now += timedelta(seconds=2)
            symbols = ["TSLA"]
        result = {"scores": [{"symbol": s, "score": 0.5, "reason": "확인"} for s in symbols]}
        return httpx.Response(200, json={"message": {"content": json.dumps(result)}})

    ai = Ollama(
        Settings(data_dir=tmp_path, trading_style="day"),
        clock=lambda: market.now,
        client=httpx.Client(
            base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(handler)
        ),
    )
    trader, broker, _, _ = day_trader(tmp_path, market=market, advisor=ai)
    try:
        report = trader.cycle(deadline=market.now + timedelta(seconds=10))
        assert report.status == "blocked"
        assert len(chats) == 2
        assert broker.calls == []
        path = next((tmp_path / "판단기록").glob("*.json"))
        record = json.loads(path.read_text(encoding="utf-8"))
        assert record["requests"][0]["validation"] == "symbol_mismatch"
        assert record["requests"][1]["validation"] == "failed"
        assert record["analysis_status"] == "error"
    finally:
        ai.close()
        trader.store.close()

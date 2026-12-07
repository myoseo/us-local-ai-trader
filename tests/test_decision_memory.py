import gzip
import json
from datetime import timedelta

import httpx
import pytest
from test_cycle import NOW, MarketFixture, make_trader
from test_ollama_cycle import ollama_fixture

from us_trader.cli import execute, parser
from us_trader.config import Settings
from us_trader.decision_memory import MAX_JSON_BYTES, DecisionMemory, read_json
from us_trader.domain import Stock, TradingError
from us_trader.ollama import Ollama
from us_trader.store import file_lock


def records(tmp_path):
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in (tmp_path / "판단기록").glob("*.json")
    ]


def review(record, **overrides):
    return {
        "schema_version": 1,
        "record_id": record["record_id"],
        "reviewed_at": (NOW + timedelta(hours=1)).isoformat(),
        "verdict": "needs_improvement",
        "assessment": "응답의 숫자와 입력 시각을 대조해야 함",
        "lesson": "진입 전 최신 현재가와 완료 일봉의 기준시각을 구별한다.",
        "outcome_status": "not_observed",
        "outcome_evidence": "체결과 이후 가격은 아직 확인하지 않음",
        "enabled": True,
        **overrides,
    }


def write_review(tmp_path, record, **overrides):
    target = tmp_path / "review.json"
    target.write_text(json.dumps(review(record, **overrides)), encoding="utf-8")
    return target


def custom_ai(
    tmp_path, *, style="swing", mode="paper", proposals=None, captured=None, malformed=False
):
    def handler(request):
        path = request.url.path
        if path == "/api/version":
            return httpx.Response(200, json={"version": "fixture"})
        if path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:8b"}]})
        if path == "/api/show":
            return httpx.Response(200, json={})
        body = json.loads(request.content)
        if captured is not None:
            captured.append(body)
        if malformed:
            return httpx.Response(200, json={"message": []})
        data = json.loads(body["messages"][1]["content"])["current_data"]
        if "scores" in body["format"]["properties"]:
            result = {
                "scores": [
                    {"symbol": c["symbol"], "score": 0.5, "reason": "완료 일봉과 현재가 비교"}
                    for c in data
                ]
            }
        else:
            result = {"proposals": proposals or []}
        return httpx.Response(
            200, json={"message": {"content": json.dumps(result)}, "done_reason": "stop"}
        )

    return Ollama(
        Settings(data_dir=tmp_path, trading_style=style),
        client=httpx.Client(
            base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(handler)
        ),
        clock=lambda: NOW,
        mode=mode,
    )


def test_each_symbol_has_its_own_input_reason_and_omitted_hold_file(tmp_path):
    class TwoStocks(MarketFixture):
        def universe(self):
            return [self.stock("ACME"), Stock("OTHER", "다른 주식", "NASDAQ", True)]

    ai = custom_ai(
        tmp_path,
        proposals=[{"symbol": "ACME", "action": "hold", "fraction": 0.0, "reason": "근거 부족"}],
    )
    trader, broker, _ = make_trader(tmp_path, market=TwoStocks(), advisor=ai)
    assert trader.cycle().status == "ok"
    saved = {r["symbol"]: r for r in records(tmp_path)}
    assert set(saved) == {"ACME", "OTHER"}
    assert saved["ACME"]["judgment_kind"] == "explicit"
    assert saved["ACME"]["judgment"]["reason"] == "근거 부족"
    assert saved["OTHER"]["judgment_kind"] == "omitted_hold"
    assert saved["OTHER"]["judgment"]["action"] == "hold"
    assert broker.calls == []
    for record in saved.values():
        assert record["us_session_date"] == "2026-10-29"
        assert record["recorded_at_kst"].endswith("+09:00")
        assert record["input"]["candidate"]["current_price"] == "99.99"
        assert record["input"]["account"]["cash"] == "1000"
        assert [r["stage"] for r in record["requests"]] == ["Ranking", "Plan"]
        assert "별도 장부" in record["execution"]


@pytest.mark.parametrize("option", ["invalid_ranking", "invalid_plan", "remote"])
def test_failed_analysis_is_preserved_without_fabricating_a_trade(tmp_path, option):
    ai = ollama_fixture(tmp_path, **{option: True})
    trader, broker, _ = make_trader(tmp_path, advisor=ai)
    assert trader.cycle().status == "blocked"
    [record] = records(tmp_path)
    assert record["analysis_status"] == "error"
    assert record["judgment_kind"] == "error"
    assert record["judgment"] is None
    assert record["error"]
    assert broker.calls == []


def test_review_is_loaded_after_restart_and_its_exact_lesson_is_archived(tmp_path):
    trader, _, _ = make_trader(tmp_path, advisor=custom_ai(tmp_path))
    assert trader.cycle().status == "ok"
    [source] = records(tmp_path)
    memory = DecisionMemory(tmp_path)
    feedback = write_review(tmp_path, source)
    memory.import_feedback(feedback, NOW + timedelta(hours=2))
    captured = []
    ai = custom_ai(tmp_path, captured=captured)
    ai.clock = lambda: NOW + timedelta(days=1)
    trader.advisor = ai
    assert trader.cycle().status == "ok"
    for request in captured:
        lessons = json.loads(request["messages"][1]["content"])["review_feedback"]
        assert lessons[0]["record_id"] == source["record_id"]
        assert lessons[0]["lesson"] == review(source)["lesson"]
        assert "outcome_evidence" not in lessons[0]
    latest = [r for r in records(tmp_path) if r["record_id"] != source["record_id"]]
    assert latest[0]["feedback_used"][0]["lesson"] == review(source)["lesson"]


@pytest.mark.parametrize("variant", ["disabled", "other_style", "demo", "future", "broken"])
def test_irrelevant_or_invalid_reviews_do_not_reach_the_model(tmp_path, variant):
    ai = custom_ai(tmp_path)
    trader, _, _ = make_trader(tmp_path, advisor=ai)
    assert trader.cycle().status == "ok"
    [source] = records(tmp_path)
    memory = DecisionMemory(tmp_path)
    feedback = write_review(tmp_path, source, enabled=variant != "disabled")
    imported = memory.import_feedback(feedback, NOW + timedelta(hours=2))
    captured = []
    ai = custom_ai(
        tmp_path,
        captured=captured,
        style="day" if variant == "other_style" else "swing",
        mode="demo" if variant == "demo" else "paper",
    )
    ai.clock = lambda: NOW if variant == "future" else NOW + timedelta(days=1)
    if variant == "broken":
        imported.write_text("broken JSON", encoding="utf-8")
    trader.advisor = ai
    assert trader.cycle().status == "ok"
    assert captured
    assert all(
        json.loads(request["messages"][1]["content"])["review_feedback"] == []
        for request in captured
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"record_id": "../outside"},
        {"record_id": "MISSING-" + "a" * 32},
        {"reviewed_at": "2026-10-29T16:00:00"},
        {"reviewed_at": (NOW - timedelta(hours=1)).isoformat()},
        {"reviewed_at": (NOW + timedelta(days=3)).isoformat()},
        {"unexpected": "field"},
    ],
)
def test_feedback_import_rejects_invalid_sources_times_and_schema(tmp_path, overrides):
    trader, _, _ = make_trader(tmp_path, advisor=custom_ai(tmp_path))
    trader.cycle()
    [source] = records(tmp_path)
    feedback = write_review(tmp_path, source, **overrides)
    with pytest.raises(TradingError, match="피드백을 가져오지 못했습니다"):
        DecisionMemory(tmp_path).import_feedback(feedback, NOW + timedelta(days=1))
    assert not list((tmp_path / "판단기록" / "피드백").glob("*.json"))


def test_cannot_submit_when_the_decision_folder_is_unwritable(tmp_path):
    (tmp_path / "판단기록").write_text("folder blocked", encoding="utf-8")
    trader, broker, _ = make_trader(tmp_path, advisor=custom_ai(tmp_path))
    assert trader.cycle().status == "blocked"
    assert broker.calls == []


def test_malformed_model_envelope_is_recorded_and_blocks_new_orders(tmp_path):
    trader, broker, _ = make_trader(tmp_path, advisor=custom_ai(tmp_path, malformed=True))
    assert trader.cycle().status == "blocked"
    [record] = records(tmp_path)
    assert record["analysis_status"] == "error"
    assert record["requests"][0]["validation"] == "failed"
    assert broker.calls == []


def test_ranked_but_unselected_candidate_is_not_relabelled_as_a_hold(tmp_path):
    class ManyStocks(MarketFixture):
        def universe(self):
            return [self.stock(f"ACME{i}") for i in range(11)]

    trader, broker, _ = make_trader(tmp_path, market=ManyStocks(), advisor=custom_ai(tmp_path))
    assert trader.cycle().status == "ok"
    saved = records(tmp_path)
    assert len(saved) == 11
    [rank_only] = [record for record in saved if record["judgment_kind"] == "ranking_only"]
    assert rank_only["judgment"] is None
    assert all(trace["stage"] == "Ranking" for trace in rank_only["requests"])
    assert broker.calls == []


def test_reviewed_source_leaves_active_folder_and_revision_uses_exact_archive(tmp_path):
    trader, _, _ = make_trader(tmp_path, advisor=custom_ai(tmp_path))
    trader.cycle()
    [source] = records(tmp_path)
    [original] = (tmp_path / "판단기록").glob("*.json")
    original_bytes = original.read_bytes()
    memory = DecisionMemory(tmp_path)
    first = memory.import_feedback(write_review(tmp_path, source), NOW + timedelta(days=1))
    second = memory.import_feedback(
        write_review(tmp_path, source, enabled=False, lesson="재평가로 이전 교훈 적용을 취소함"),
        NOW + timedelta(days=1),
    )
    assert first == second
    assert records(tmp_path) == []
    [archive] = memory.archive_dir.glob("*.json.gz")
    assert gzip.decompress(archive.read_bytes()) == original_bytes
    assert memory.source(source["record_id"]) == source
    assert memory.source(source["record_id"], {source["record_id"]: [original]}) == source
    assert memory.lessons("swing", "paper", {"ACME"}, NOW + timedelta(days=1)) == []


def test_running_older_runner_defers_cleanup_until_updated_runner_owns_lock(tmp_path):
    trader, _, _ = make_trader(tmp_path, advisor=custom_ai(tmp_path))
    trader.cycle()
    [source] = records(tmp_path)
    memory = DecisionMemory(tmp_path)
    at = NOW + timedelta(days=1)
    with file_lock(tmp_path / "run.lock"):
        memory.import_feedback(write_review(tmp_path, source), at)
        assert memory.last_cleanup == {"archived": [], "failed": [], "deferred": True}
        assert records(tmp_path) == [source]
        assert memory.lessons("swing", "paper", {"ACME"}, at)
    with file_lock(tmp_path / "run.lock"):
        result = memory.cleanup_reviewed(at, running=True)
        assert result["archived"] == [source["record_id"]]
        assert records(tmp_path) == []
        assert memory.lessons("swing", "paper", {"ACME"}, at)


def test_cleanup_leaves_unreviewed_error_pending_and_conflicting_archives(tmp_path):
    trader, _, _ = make_trader(tmp_path, advisor=custom_ai(tmp_path))
    trader.cycle()
    [source] = records(tmp_path)
    [original] = (tmp_path / "판단기록").glob("*.json")
    memory = DecisionMemory(tmp_path)
    at = NOW + timedelta(days=1)
    assert memory.cleanup_reviewed(at)["archived"] == []
    for status in ("error", "pending"):
        copy = {**source, "analysis_status": status, "record_id": f"OTHER-{status[0] * 32}"}
        # Valid error ID, while the pending source is never eligible for feedback.
        if status == "pending":
            copy["record_id"] = "PENDING-" + "a" * 32
        path = memory.root / f"other_{copy['record_id']}.json"
        path.write_text(json.dumps(copy), encoding="utf-8")
        if status == "error":
            memory.import_feedback(write_review(tmp_path, copy), at)
    before = {p: p.read_bytes() for p in memory.root.glob("*.json")}
    memory.archive_dir.mkdir(exist_ok=True)
    target = memory.archive_dir / (original.name + ".gz")
    target.write_bytes(gzip.compress(b'{"conflicting":true}'))
    memory.import_feedback(write_review(tmp_path, source), at)
    assert memory.last_cleanup["failed"] == [source["record_id"] + ".json"]
    assert {p: p.read_bytes() for p in memory.root.glob("*.json")} == before
    assert memory.lessons("swing", "paper", {"ACME"}, at)


def test_archive_decompression_is_bounded(tmp_path):
    path = tmp_path / "oversized.json.gz"
    path.write_bytes(gzip.compress(b" " * (MAX_JSON_BYTES + 1)))
    with pytest.raises(ValueError, match="JSON"):
        read_json(path)


def test_record_commands_need_no_broker_or_model_connection(tmp_path):
    settings = Settings(data_dir=tmp_path)
    assert execute(parser().parse_args(["records"]), settings) == 0
    assert (tmp_path / "판단기록" / "피드백").is_dir()
    trader, _, _ = make_trader(tmp_path, advisor=custom_ai(tmp_path))
    trader.cycle()
    [source] = records(tmp_path)
    path = write_review(tmp_path, source)
    assert execute(parser().parse_args(["feedback", str(path)]), settings) == 0

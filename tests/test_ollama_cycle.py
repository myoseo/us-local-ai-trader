import json

import httpx
import pytest
from test_cycle import NOW, make_trader

from us_trader.config import Settings
from us_trader.ollama import Ollama


def ollama_fixture(
    data_dir, *, invalid_ranking=False, invalid_plan=False, remote=False, expect_skill=False
):
    def handler(request):
        path = request.url.path
        if path == "/api/version":
            return httpx.Response(200, json={"version": "fixture"})
        if path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen3:8b"}]})
        if path == "/api/show":
            return httpx.Response(
                200, json={"remote_host": "https://remote.invalid"} if remote else {}
            )
        assert path == "/api/chat"
        body = json.loads(request.content)
        assert body["think"] is False and body["stream"] is False
        assert body["format"]["additionalProperties"] is False
        if expect_skill:
            assert "day-trader-swing" in body["messages"][0]["content"]
            assert "completed daily bars" in body["messages"][0]["content"]
        if "scores" in body["format"]["properties"]:
            result = {
                "scores": [
                    {
                        "symbol": "UNKNOWN" if invalid_ranking else "ACME",
                        "score": 0.5,
                        "reason": "일봉 수치 비교",
                    }
                ]
            }
        else:
            result = {
                "proposals": [
                    {
                        "symbol": "ACME",
                        "action": "buy",
                        "fraction": "wrong" if invalid_plan else 0.5,
                        "reason": "현재가와 완료 일봉 비교",
                    }
                ]
            }
        return httpx.Response(
            200,
            json={"message": {"content": json.dumps(result)}, "done": True, "done_reason": "stop"},
        )

    return Ollama(
        Settings(data_dir=data_dir),
        clock=lambda: NOW,
        client=httpx.Client(
            base_url="http://127.0.0.1:11434", transport=httpx.MockTransport(handler)
        ),
    )


def test_structured_ollama_responses_drive_validated_order_cycle(tmp_path) -> None:
    trader, broker, _ = make_trader(tmp_path, advisor=ollama_fixture(tmp_path))
    assert trader.cycle().status == "ok"
    assert broker.calls[0].quantity == 4


def test_downloaded_skill_methodology_reaches_local_model(tmp_path) -> None:
    trader, broker, _ = make_trader(tmp_path, advisor=ollama_fixture(tmp_path, expect_skill=True))
    assert trader.cycle().status == "ok"
    assert broker.calls[0].quantity == 4


@pytest.mark.parametrize(
    "options",
    [
        {"invalid_ranking": True},
        {"invalid_plan": True},
        {"remote": True},
    ],
)
def test_invalid_or_remote_ai_cannot_trigger_orders(tmp_path, options) -> None:
    trader, broker, _ = make_trader(tmp_path, advisor=ollama_fixture(tmp_path, **options))
    assert trader.cycle().status == "blocked"
    assert broker.calls == []

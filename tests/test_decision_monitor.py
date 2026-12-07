import json
from datetime import timedelta

import pytest
from test_cycle import NOW, make_trader
from test_ollama_cycle import ollama_fixture

from us_trader.cli import parser
from us_trader.decision_memory import DecisionMemory, atomic_json
from us_trader.decision_monitor import DecisionFeed, DecisionMonitor, NewJudgments, judgment_label


def write_record(
    tmp_path, *, mode="paper", style="swing", symbol="ACME", status="ok", kind="explicit"
):
    record_id = symbol + "-" + "a" * 32
    record = {
        "record_id": record_id,
        "recorded_at": NOW.isoformat(),
        "mode": mode,
        "trading_style": style,
        "symbol": symbol,
        "analysis_status": status,
        "judgment_kind": kind,
        "input": {"candidate": {"current_price": "99.99", "current_at": NOW.isoformat()}},
        "judgment": {"action": "buy", "fraction": 0.25, "reason": f"{mode}의 입력 근거"}
        if status == "ok"
        else None,
        "error": "모델 응답 오류" if status == "error" else None,
    }
    filename = f"2026-10-30_00-00-00_{mode}_{style}_{record_id}.json"
    memory = DecisionMemory(tmp_path)
    memory.save(filename, record)
    return memory.root / filename, record


def test_paper_live_and_demo_records_are_shown_separately(tmp_path):
    for mode in ("paper", "live", "demo"):
        write_record(tmp_path, mode=mode)
    reader = DecisionFeed(tmp_path)
    for mode in ("paper", "live", "demo"):
        feed = reader.read(mode, NOW)
        assert feed.total == 1
        assert len(feed.records) == 1
        assert feed.records[0]["mode"] == mode
        assert feed.records[0]["judgment"]["reason"] == f"{mode}의 입력 근거"


def test_actual_paper_cycle_writes_a_visible_paper_judgment(tmp_path):
    trader, broker, _ = make_trader(tmp_path, advisor=ollama_fixture(tmp_path))
    assert trader.cycle().status == "ok"
    reader = DecisionFeed(tmp_path)
    [record] = reader.read("paper", NOW).records
    assert record["symbol"] == "ACME"
    assert judgment_label(record) == "매수 제안"
    assert record["judgment"]["reason"] == "현재가와 완료 일봉 비교"
    assert len(broker.calls) == 1
    assert reader.read("live", NOW).records == []


def test_pending_file_is_reloaded_when_analysis_finishes(tmp_path):
    path, record = write_record(tmp_path, status="pending", kind="pending")
    reader = DecisionFeed(tmp_path)
    [first] = reader.read("paper", NOW).records
    assert judgment_label(first) == "분석 중"
    record.update(
        analysis_status="ok",
        judgment_kind="explicit",
        judgment={"action": "hold", "fraction": 0.0, "reason": "지금은 근거 부족"},
    )
    atomic_json(path, record)
    [second] = reader.read("paper", NOW).records
    assert judgment_label(second) == "보유 제안"
    assert second["judgment"]["reason"] == "지금은 근거 부족"


def test_unreadable_record_does_not_hide_other_records_and_recovers(tmp_path):
    path, record = write_record(tmp_path)
    bad_path, _ = write_record(tmp_path, symbol="BAD")
    bad_path.write_text('{"partial":', encoding="utf-8")
    reader = DecisionFeed(tmp_path)
    feed = reader.read("paper", NOW)
    assert len(feed.records) == 1 and feed.unreadable == 1
    atomic_json(bad_path, {**record, "record_id": "BAD-" + "a" * 32, "symbol": "BAD"})
    assert len(reader.read("paper", NOW).records) == 2
    assert path.exists()


def test_mislabelled_file_does_not_leak_a_live_record_into_paper(tmp_path):
    path, record = write_record(tmp_path)
    atomic_json(path, {**record, "mode": "live"})
    feed = DecisionFeed(tmp_path).read("paper", NOW)
    assert feed.records == [] and feed.unreadable == 1


def test_market_waiting_and_old_heartbeat_are_distinguished(tmp_path):
    atomic_json(
        tmp_path / "paper" / "portfolio.json",
        {
            "mode": "paper",
            "updated_at": NOW.isoformat(),
            "reports": {"day": {"status": "market_closed"}, "swing": {"status": "market_closed"}},
        },
    )
    reader = DecisionFeed(tmp_path)
    feed = reader.read("paper", NOW)
    assert feed.records == []
    assert feed.reports["day"]["status"] == "market_closed"
    assert feed.stale is False
    assert reader.read("paper", NOW + timedelta(minutes=2)).stale is True
    assert reader.read("live", NOW).heartbeat is None


def test_single_strategy_event_tail_is_read_even_with_partial_last_line(tmp_path):
    directory = tmp_path / "paper"
    directory.mkdir()
    event = {"event": "cycle", "at": NOW.isoformat(), "status": "no_day_setups", "skipped": []}
    (directory / "events.jsonl").write_text(json.dumps(event) + '\n{"part', encoding="utf-8")
    feed = DecisionFeed(tmp_path).read("paper", NOW)
    assert feed.reports["single"]["status"] == "no_day_setups"
    assert feed.stale is False


def test_new_collection_event_overrides_an_old_waiting_snapshot(tmp_path):
    atomic_json(
        tmp_path / "paper" / "portfolio.json",
        {
            "mode": "paper",
            "updated_at": (NOW - timedelta(minutes=5)).isoformat(),
            "reports": {"day": {"status": "market_closed"}},
        },
    )
    event = {"event": "scan_progress", "at": NOW.isoformat(), "completed": 100, "total": 1000}
    (tmp_path / "paper" / "events.jsonl").write_text(json.dumps(event) + "\n", encoding="utf-8")
    feed = DecisionFeed(tmp_path).read("paper", NOW)
    assert feed.reports["single"]["status"] == "collecting_data"
    assert feed.stale is False


def test_only_new_completions_alert_once_and_modes_have_separate_baselines(tmp_path):
    _, pending = write_record(tmp_path, status="pending")
    notifications = NewJudgments()
    assert notifications.update("paper", []) == 0
    assert notifications.update("paper", [pending]) == 0
    finished = {**pending, "analysis_status": "ok"}
    assert notifications.update("paper", [finished]) == 1
    assert notifications.update("paper", [finished]) == 0
    assert notifications.update("live", [finished]) == 0
    assert notifications.update("paper", [finished]) == 0
    failed = {**pending, "record_id": "FAILED", "analysis_status": "error"}
    assert notifications.update("paper", [finished, failed]) == 1
    assert notifications.update("paper", [finished, failed]) == 0


def test_empty_view_does_not_create_trade_state_or_call_services(tmp_path):
    feed = DecisionFeed(tmp_path).read("paper", NOW)
    assert feed.records == [] and feed.total == 0
    assert feed.heartbeat is None and feed.stale
    assert list(tmp_path.iterdir()) == []
    arguments = parser().parse_args(["monitor"])
    assert arguments.mode == "paper"
    assert parser().parse_args(["run", "--monitor"]).monitor


def test_real_window_filters_modes_and_refreshes_reason_without_restart(tmp_path):
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("A desktop display is required")
    root.withdraw()
    try:
        path, record = write_record(tmp_path)
        write_record(tmp_path, mode="live", symbol="OTHER")
        monitor = DecisionMonitor(root, tmp_path)
        root.update_idletasks()
        [row] = monitor.table.get_children()
        assert "paper의 입력 근거" in monitor.detail.get("1.0", "end")
        record["judgment"]["reason"] = "신규로 갱신된 모의 판단 이유"
        atomic_json(path, record)
        monitor.refresh()
        root.update_idletasks()
        assert "신규로 갱신된 모의 판단 이유" in monitor.detail.get("1.0", "end")
        monitor.mode.set("live")
        monitor.change_mode()
        root.update_idletasks()
        assert len(monitor.table.get_children()) == 1
        assert "live의 입력 근거" in monitor.detail.get("1.0", "end")
        assert "신규로 갱신된 모의 판단 이유" not in monitor.detail.get("1.0", "end")
    finally:
        root.destroy()

from dataclasses import replace
from datetime import timedelta
from decimal import Decimal as D

import httpx
import pytest
from test_cycle import NOW, AdvisorFixture, BrokerFixture
from test_day_cycle import DayMarket

from us_trader.config import Settings
from us_trader.domain import ApiError, OrderRequest, OrderUncertain, Position, TradingError
from us_trader.engine import Trader
from us_trader.portfolio import Portfolio
from us_trader.store import Store
from us_trader.toss import Toss


def make_portfolio(tmp_path, *, broker=None, market=None, advisors=None):
    market = market or DayMarket()
    broker = broker or BrokerFixture()
    advisors = advisors or {
        "day": AdvisorFixture({"proposals": [
            {"symbol": "ACME", "action": "buy", "fraction": 0.45, "reason": "fixture"}
        ]}),
        "swing": AdvisorFixture({"proposals": [
            {"symbol": "ACME", "action": "buy", "fraction": 0.70, "reason": "fixture"}
        ]}),
    }
    portfolio = Portfolio(
        market, broker, advisors, Store(tmp_path), Settings(data_dir=tmp_path), lambda: market.now
    )
    return portfolio, broker, advisors, market


def test_combined_cycle_shares_cash_and_owns_same_symbol_separately(tmp_path):
    portfolio, broker, advisors, _ = make_portfolio(tmp_path)
    reports = portfolio.cycle()
    assert reports["day"].status == "ok" and reports["swing"].status == "ok"
    assert [r.quantity for r in broker.calls] == [4, 4]
    snapshot = portfolio.snapshot()
    for style in ("swing", "day"):
        account = snapshot["strategies"][style]
        assert account["allocated_cash"] is None
        assert D(account["available_cash"]) == D("191.11192")
        assert account["cash_scope"] == "shared"
        assert account["positions"][0]["symbol"] == "ACME"
        assert D(account["positions"][0]["quantity"]) == D(4)
    assert broker.account().positions["ACME"].quantity == 8
    assert sum(a.calls for a in advisors.values()) == 2


def test_day_close_sells_only_day_shares_and_does_not_rerun_swing_ai(tmp_path):
    portfolio, broker, advisors, market = make_portfolio(tmp_path)
    portfolio.cycle()
    market.now = NOW.replace(hour=19, minute=56)
    reports = portfolio.cycle()
    assert reports["day"].status == "day_exiting"
    assert broker.calls[-1].side == "SELL" and broker.calls[-1].quantity == 4
    assert broker.account().positions["ACME"].quantity == 4
    assert advisors["swing"].calls == 1
    snapshot = portfolio.snapshot()["strategies"]
    assert snapshot["day"]["positions"] == []
    assert D(snapshot["day"]["realized_pnl"]) == D("-0.88800")
    assert D(snapshot["swing"]["positions"][0]["quantity"]) == 4


def test_restart_keeps_reserved_buy_cash_and_cancels_only_day_order(tmp_path):
    class Partial(BrokerFixture):
        def __init__(self):
            super().__init__()
            self.canceled = []

        def place(self, request):
            order_id = super().place(request)
            if request.side == "BUY" and len(self.calls) == 1:
                self.positions[request.symbol] = Position(request.symbol, D(2), request.price)
                self.orders[order_id] = replace(
                    self.orders[order_id],
                    status="PARTIAL_FILLED",
                    filled=D(2),
                    filled_amount=request.price * 2,
                    commission=request.price * 2 * D("0.001"),
                )
            return order_id

        def cancel(self, order_id):
            self.canceled.append(order_id)
            order = self.orders[order_id]
            self.cash += (order.quantity - order.filled) * order.price * D("1.001")
            self.orders[order_id] = replace(order, status="CANCELED")
            return "cancel-operation"

    p, broker, _, market = make_portfolio(tmp_path, broker=Partial())
    p.cycle()
    state = p.snapshot()["strategies"]
    assert D(state["day"]["reserved_cash"]) > 202
    assert D(state["swing"]["available_cash"]) == D(state["day"]["available_cash"])
    assert D(state["swing"]["available_cash"]) < broker.account().cash
    assert len(broker.calls) == 1
    p.close()
    p.store.close()
    restarted, _, _, _ = make_portfolio(tmp_path, broker=broker, market=market)
    market.now = NOW.replace(hour=19, minute=56)
    assert restarted.cycle()["day"].status == "day_exiting"
    assert broker.canceled == ["1"]
    assert broker.calls[-1].side == "SELL" and broker.calls[-1].quantity == 2
    assert restarted.snapshot()["strategies"]["day"]["positions"] == []


def test_uncertain_order_freezes_both_strategies_and_survives_restart(tmp_path):
    class LostReply(BrokerFixture):
        def place(self, request):
            super().place(request)
            raise OrderUncertain("fixture lost reply")

    p, broker, _, market = make_portfolio(tmp_path, broker=LostReply())
    assert all(r.status == "blocked" for r in p.cycle().values())
    assert len(broker.calls) == 1
    p.close()
    p.store.close()
    restarted, _, _, _ = make_portfolio(tmp_path, broker=broker, market=market)
    assert all(r.status == "blocked" for r in restarted.cycle().values())
    assert len(broker.calls) == 1


def test_account_deposit_and_withdrawal_update_shared_budget_without_fake_loss(tmp_path):
    hold = {s: AdvisorFixture({"proposals": []}) for s in ("swing", "day")}
    p, broker, _, _ = make_portfolio(tmp_path, advisors=hold)
    p.cycle()
    broker.cash += D(100)
    state = p.snapshot()["strategies"]
    assert D(state["swing"]["available_cash"]) == 1100
    assert D(state["day"]["available_cash"]) == 1100
    broker.cash -= D(200)
    state = p.snapshot()["strategies"]
    assert D(state["swing"]["available_cash"]) == 900
    assert D(state["day"]["available_cash"]) == 900
    assert all(D(row["total_pnl"]) == 0 and row["return_percent"] is None for row in state.values())


def test_shared_cash_tracks_balance_changes(tmp_path):
    p, broker, _, _ = make_portfolio(tmp_path)
    broker.cash = D("75.50")
    assert D(p.snapshot()["shared_available_cash"]) == D("75.50")
    broker.cash = D("375.25")
    reports = p.cycle()
    assert reports["day"].status == reports["swing"].status == "ok"
    assert [request.quantity for request in broker.calls] == [1, 1]
    assert D(p.snapshot()["shared_available_cash"]) == broker.account().cash
    assert all(
        D(s["available_cash"]) == broker.account().cash
        for s in p.snapshot()["strategies"].values()
    )


def test_existing_split_book_uses_shared_balance_without_reassigning_ownership(tmp_path):
    p, broker, _, _ = make_portfolio(tmp_path)
    broker.cash = D("75.50")
    p.store.put_many({
        "strategy_funding": {"day": "37.75", "swing": "37.75"},
        "portfolio_mode": "combined",
    })
    broker.cash = D("375.25")
    snapshot = p.snapshot()
    assert snapshot["shared_available_cash"] == "375.25000000"
    assert p.store.get("portfolio_mode") == "combined_shared"
    assert p.store.get("strategy_funding") == {"day": "37.75", "swing": "37.75"}
    assert all(row["allocated_cash"] is None for row in snapshot["strategies"].values())


def test_existing_split_book_keeps_trade_ownership_after_switching_to_shared_cash(tmp_path):
    p, broker, _, market = make_portfolio(tmp_path)
    p.cycle()
    p.store.put_many({
        "strategy_funding": {"day": "500", "swing": "500"},
        "portfolio_mode": "combined",
    })
    state = p.snapshot()
    assert D(state["shared_available_cash"]) == broker.account().cash
    assert [D(state["strategies"][s]["positions"][0]["quantity"])
            for s in ("day", "swing")] == [4, 4]
    market.now = NOW.replace(hour=19, minute=56)
    assert p.cycle()["day"].status == "day_exiting"
    assert broker.account().positions["ACME"].quantity == 4
    assert p.snapshot()["strategies"]["swing"]["positions"][0]["quantity"] == "4"


def test_external_position_change_freezes_both_without_adopting_ownership(tmp_path):
    p, broker, _, _ = make_portfolio(tmp_path)
    p.cycle()
    broker.positions["ACME"] = replace(broker.positions["ACME"], quantity=D(9))
    assert all(r.status == "blocked" for r in p.cycle().values())
    assert len(broker.calls) == 2


def test_snapshot_reports_net_return_and_holdings_without_triggering_target_sell(tmp_path):
    p, broker, _, market = make_portfolio(tmp_path)
    p.cycle()
    market.price = D("111.222111")
    state = p.snapshot()["strategies"]
    for row in state.values():
        assert D(row["total_pnl"]) == D("40.444404")
        assert D(row["return_percent"]) == 10
        assert D(row["positions"][0]["quantity"]) == 4
    assert len(broker.calls) == 2
    assert (p.store.root / "portfolio.html").exists()


def test_unavailable_valuation_does_not_report_zero_profit(tmp_path):
    p, _, _, market = make_portfolio(tmp_path)
    p.cycle()
    market.quotes = lambda symbols: {}
    assert all(
        row["return_percent"] is None and row["unrealized_pnl"] is None
        for row in p.snapshot()["strategies"].values()
    )


def test_legacy_standalone_cannot_trade_after_combined_book_is_initialized(tmp_path):
    p, broker, _, market = make_portfolio(tmp_path)
    p.cycle()
    legacy = Trader(market, broker, AdvisorFixture(), p.store, Settings(), lambda: market.now)
    assert legacy.cycle().status == "blocked"
    assert len(broker.calls) == 2


def test_initial_combined_snapshot_refuses_cutover_while_another_loop_is_running(tmp_path):
    p, broker, _, _ = make_portfolio(tmp_path)
    with p.store.exclusive("run.lock"):
        with pytest.raises(TradingError):
            p.snapshot()
    assert broker.calls == []
    assert D(p.snapshot()["strategies"]["swing"]["available_cash"]) == 1000


def test_two_combined_loop_owners_cannot_run_together(tmp_path):
    p, _, _, _ = make_portfolio(tmp_path)
    other, _, _, _ = make_portfolio(tmp_path)
    with p.running():
        with pytest.raises(TradingError):
            with other.running():
                pytest.fail("second loop acquired ownership")


def test_late_swing_analysis_prioritizes_day_close_in_last_minute(tmp_path):
    p, broker, advisors, market = make_portfolio(tmp_path)
    p.cycle()

    class Slow(AdvisorFixture):
        def propose(self, candidates, account, *, deadline=None):
            assert deadline is not None
            market.now = NOW.replace(hour=19, minute=59, second=10)
            return super().propose(candidates, account, deadline=deadline)

    p.close()
    p.store.close()
    advisors["swing"] = Slow()
    restarted, _, _, _ = make_portfolio(tmp_path, broker=broker, market=market, advisors=advisors)
    market.now = NOW.replace(hour=19, minute=54)
    assert restarted.cycle()["day"].status == "day_exiting"
    assert broker.calls[-1].side == "SELL" and broker.calls[-1].quantity == 4
    assert broker.account().positions["ACME"].quantity == 4


def test_day_exit_leaves_swings_pending_sell_untouched(tmp_path):
    class PendingSwingSell(BrokerFixture):
        def __init__(self):
            super().__init__()
            self.pending_once = True

        def place(self, request):
            if request.side == "SELL" and self.pending_once:
                self.pending_once = False
                before = self.account()
                oid = super().place(request)
                self.cash = before.cash
                self.positions = before.positions
                self.orders[oid] = replace(
                    self.orders[oid],
                    status="PENDING",
                    filled=D(0),
                    filled_amount=None,
                    commission=None,
                    tax=None,
                    average=None,
                )
                return oid
            return super().place(request)

        def sellable(self, symbol):
            reserved = sum(
                (
                    o.quantity - o.filled
                    for o in self.open_orders()
                    if o.symbol == symbol and o.side == "SELL"
                ),
                D(0),
            )
            return super().sellable(symbol) - reserved

    p, broker, advisors, market = make_portfolio(tmp_path, broker=PendingSwingSell())
    p.cycle()
    p.close()
    p.store.close()
    advisors["swing"] = AdvisorFixture(
        {"proposals": [{"symbol": "ACME", "action": "sell", "fraction": 1, "reason": "fixture"}]}
    )
    p, _, _, _ = make_portfolio(tmp_path, broker=broker, market=market, advisors=advisors)
    market.now = NOW.replace(hour=15, minute=30)
    p.cycle()
    assert broker.orders["3"].status == "PENDING"
    market.now = NOW.replace(hour=19, minute=56)
    assert p.cycle()["day"].status == "day_exiting"
    assert broker.orders["3"].status == "PENDING"
    assert broker.account().positions["ACME"].quantity == 4
    assert p.snapshot()["strategies"]["day"]["positions"] == []


def test_operator_resolve_restores_correct_strategy_without_retransmitting(tmp_path):
    class LostReply(BrokerFixture):
        def place(self, request):
            super().place(request)
            raise OrderUncertain("fixture")

    p, broker, _, _ = make_portfolio(tmp_path, broker=LostReply())
    p.cycle()
    intent = p.history()["day"][0]
    p.resolve(intent["id"], order_id="1")
    snapshot = p.snapshot()["strategies"]
    assert D(snapshot["day"]["positions"][0]["quantity"]) == 4
    assert snapshot["swing"]["positions"] == []
    assert len(broker.calls) == 1


def test_read_only_toss_connection_blocks_create_and_cancel_before_network():
    requests = []

    def handler(request):
        requests.append(request)
        raise AssertionError("No network allowed")

    api = Toss(
        replace(Settings(), client_id="fixture", client_secret="fixture", account_seq="7"),
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        read_only=True,
    )
    with pytest.raises(TradingError):
        api.place(OrderRequest("fixture", "ACME", "BUY", 1, D(10)))
    with pytest.raises(TradingError):
        api.cancel("fixture")
    assert requests == []
    api.close()


def test_preflight_read_failure_does_not_create_unknown_or_freeze_other_strategy(tmp_path):
    class ReadFailure(BrokerFixture):
        def __init__(self):
            super().__init__()
            self.fee_calls = 0

        def commission(self):
            self.fee_calls += 1
            if self.fee_calls == 2:
                raise ApiError(503, "fixture-preflight-query-failed")
            return super().commission()

    p, broker, _, _ = make_portfolio(tmp_path, broker=ReadFailure())
    reports = p.cycle()
    assert p.history()["day"][0]["status"] == "NOT_SUBMITTED"
    assert reports["swing"].status == "ok"
    assert len(broker.calls) == 1
    assert p.snapshot()["strategies"]["day"]["positions"] == []


def test_fill_book_keeps_submission_order_when_wall_clock_moves_backwards(tmp_path):
    p, broker, _, market = make_portfolio(tmp_path)
    p.cycle()
    market.now -= timedelta(seconds=1)
    market.price = D(98)
    assert p.cycle(force=True)["day"].status == "day_exiting"
    assert broker.account().positions["ACME"].quantity == 4
    assert p.snapshot()["strategies"]["day"]["positions"] == []

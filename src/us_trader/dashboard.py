from __future__ import annotations

import time
from datetime import datetime
from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from .domain import KOREA


def local_time(value: object) -> str:
    if not isinstance(value, str):
        return "시각 없음"
    try:
        return datetime.fromisoformat(value).astimezone(KOREA).strftime("%Y-%m-%d %H:%M:%S KST")
    except ValueError:
        return "시각 확인 필요"


def amount(value: object, *, percent: bool = False) -> str:
    if value is None:
        return "—"
    number = float(str(value))
    return f"{number:+.2f}%" if percent else f"${number:,.2f}"


def write_dashboard(root: Path, snapshot: dict[str, Any]) -> Path:
    snapshot = {**snapshot, "updated_at": local_time(snapshot.get("updated_at"))}
    cards: list[str] = []
    states = {
        "ok": "점검 완료",
        "market_closed": "정규장 대기",
        "blocked": "확인 필요",
        "day_exiting": "단타 청산 중",
        "day_flat": "단타 보유 없음",
        "waiting_for_cancel": "취소 확인 중",
        "waiting_for_next_check": "다음 점검 대기",
        "paused_for_day_close": "단타 마감 처리 우선",
        "no_day_setups": "단타 진입 신호 없음",
        "waiting_for_opening_range": "개장범위 확인 대기",
        "day_entry_window_closed": "단타 신규 진입 종료",
    }
    for style, title, subtitle in (
        ("swing", "스윙", "수일~수주 보유"),
        ("day", "단타", "당일 청산 시도"),
    ):
        data = snapshot.get("strategies", {}).get(style, {})
        rows = []
        for position in data.get("positions", []):
            rows.append(
                "<tr>"
                + "".join(
                    f"<td>{escape(str(value))}</td>"
                    for value in (
                        position["symbol"],
                        position["quantity"],
                        amount(position.get("average_cost")),
                        amount(position.get("price")),
                        amount(position.get("market_value")),
                        amount(position.get("unrealized_pnl")),
                        local_time(position.get("price_at")),
                    )
                )
                + "</tr>"
            )
        positions = "".join(rows) or '<tr><td colspan="7" class="empty">보유 종목 없음</td></tr>'
        report = snapshot.get("reports", {}).get(style, {})
        status = states.get(report.get("status", ""), report.get("status", "조회 기록"))
        metrics = (
            ("공통 계좌 현금", amount(snapshot.get("account_available_cash"))),
            ("공통 주문 가능 현금", amount(data.get("available_cash"))),
            ("미체결 매수 예약", amount(data.get("reserved_cash"))),
            ("실현 손익", amount(data.get("realized_pnl"))),
            ("평가 손익", amount(data.get("unrealized_pnl"))),
            ("매매 수익률", amount(data.get("return_percent"), percent=True)),
        )
        boxes = "".join(
            f'<div class="metric"><span>{escape(label)}</span><strong>{value}</strong></div>'
            for label, value in metrics
        )
        note = (
            "수수료·세금 일부 추정값 포함"
            if data.get("fees_estimated")
            else "기록된 수수료·세금 반영"
        )
        skips = " · ".join(str(s) for s in report.get("skipped", []))
        cards.append(f"""<section class="card {style}"><div class="cardhead"><div><h2>{title}</h2><p>{subtitle}</p></div><span class="pill">{escape(status)}</span></div>
<div class="metrics">{boxes}</div><p class="note">{note} · 누적 매수 원가 {amount(data.get("purchase_cost"))}</p>
<div class="scroll"><table><thead><tr><th>종목</th><th>수량</th><th>평균 원가</th><th>최근 가격</th><th>평가액</th><th>평가 손익</th><th>시세 기준 시각</th></tr></thead><tbody>{positions}</tbody></table></div><p class="note">{escape(skips)}</p></section>""")
    error = snapshot.get("error")
    warning = (
        f'<aside class="warning">{escape(str(error))} · 숫자는 마지막 정상 조회 기록입니다.</aside>'
        if error
        else ""
    )
    raw_shortfall = snapshot.get("unavailable_cash", "0")
    if float(str(raw_shortfall)) > 0.01:
        warning += f'<aside class="warning">실제 주문 가능 금액과 장부 현금 차이 {amount(raw_shortfall)}: 출금·결제·예약 등을 수익이나 손실로 단정하지 않고 두 전략의 주문 가능 금액을 비례 축소했습니다.</aside>'
    mode = "실제 토스 계좌" if snapshot.get("mode") == "live" else "모의 계좌"
    funding = snapshot.get("toss_funding")
    if funding:
        mode += (
            f' · 토스 USD 주문 가능 현금 {amount(funding["cash_buying_power"])}'
            f' ({escape(local_time(funding["as_of"]))})'
        )
    html = f"""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="30"><title>스윙·단타 전략 현황</title>
<style>:root{{color-scheme:dark}}*{{box-sizing:border-box}}body{{margin:0;background:#0d1320;color:#eaf0fa;font:15px/1.65 "Segoe UI","맑은 고딕",sans-serif}}main{{max-width:1180px;margin:38px auto;padding:0 24px}}h1{{font-size:30px;margin:0}}h2{{font-size:25px;margin:0}}p{{margin:4px 0;color:#aebbd0}}header{{display:flex;justify-content:space-between;gap:24px;align-items:center;margin-bottom:24px}}.account{{text-align:right}}.account strong{{font-size:26px;color:#fafcff}}.card{{border:1px solid #29364b;border-radius:18px;background:#141e30;margin:20px 0;padding:24px;border-top:3px solid #65a9ff}}.card.day{{border-top-color:#59d9ac}}.cardhead{{display:flex;justify-content:space-between;align-items:center}}.pill{{border:1px solid #40516d;border-radius:20px;padding:4px 12px;font-size:13px}}.metrics{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:22px 0 12px}}.metric{{background:#1c2a40;border-radius:11px;padding:14px}}.metric span{{display:block;color:#b7c6db;font-size:13px}}.metric strong{{font-size:25px;font-variant-numeric:tabular-nums}}.note{{font-size:12px;margin:10px 0;color:#a7b7ce}}.scroll{{overflow:auto}}table{{width:100%;border-collapse:collapse;white-space:nowrap;font-size:13px}}th,td{{text-align:right;padding:12px 10px;border-bottom:1px solid #2a3850}}th:first-child,td:first-child{{text-align:left}}th{{color:#b5c7df}}.empty{{text-align:center!important;color:#a7b7ce}}.warning{{padding:12px 18px;background:#40351e;border:1px solid #846a35;border-radius:10px;margin:12px 0}}footer{{color:#aebbd0;font-size:12px;margin:24px 0}}@media(max-width:700px){{header{{display:block}}.account{{text-align:left;margin-top:12px}}.metrics{{grid-template-columns:repeat(2,1fr)}}main{{padding:0 12px;margin-top:20px}}.card{{padding:16px}}.metric strong{{font-size:22px}}}}</style></head><body><main><header><div><p>전략별 자금과 성과</p><h1>스윙 · 단타 현황</h1><p>{mode} · 마지막 자료 {escape(str(snapshot.get("updated_at", "기록 없음")))}</p></div><div class="account"><p>실계좌/모의계좌 주문 가능 현금</p><strong>{amount(snapshot.get("account_available_cash"))}</strong></div></header>{warning}{"".join(cards)}
<footer><p>매매 수익률 = (실현 손익 + 평가 손익) ÷ 누적 매수 원가 × 100. 아직 매수하지 않았거나 시세가 없으면 —로 표시합니다. 기간·연환산 수익률이 아닙니다.</p><p>수수료와 세금은 해당 전략의 체결 기록에 귀속합니다. 입출금을 매매 수익으로 세지 않습니다. 이 화면은 읽기 전용이며 주문 버튼이 없습니다.</p><p>30초마다 저장된 파일을 다시 읽습니다. 프로그램이 중지되면 마지막 자료 시각이 더는 갱신되지 않습니다. 시세는 각 행의 기준 시각을 확인하세요.</p></footer></main></body></html>"""
    target = root / "portfolio.html"
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=root, suffix=".html.tmp", delete=False
    ) as handle:
        handle.write(html)
        temporary = Path(handle.name)
    try:
        for attempt in range(6):
            try:
                temporary.replace(target)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.02 * (attempt + 1))
    finally:
        temporary.unlink(missing_ok=True)
    return target

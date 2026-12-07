"""Publish readable review reports and open the latest local HTML report."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
import webbrowser
from datetime import datetime
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "검토보고서"
RUNS = ROOT / ".scratch" / "three-bundle-supervision" / "runs"
LINK = re.compile(r"(!?\[[^\]\n]+\])\((<[^>\n]+>|[^)\n]+)\)")
REPORT_NAME = re.compile(r"^(\d{2})-(\d{2})-(\d{2})_.+_종합검토\.html$")
PURPOSE_LABELS = {"feedback": "피드백", "learning": "학습평가"}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rebase_links(content: str, source: Path, destination: Path) -> str:
    def replace(match: re.Match[str]) -> str:
        label, target = match.groups()
        target = target.removeprefix("<").removesuffix(">")
        if target.startswith("#"):
            return match.group(0)
        parts = urlsplit(target)
        if parts.scheme and not re.match(r"^[A-Za-z]:[/\\]", target):
            return match.group(0) if parts.scheme in {"http", "https", "mailto"} else label
        original = Path(unquote(parts.path))
        original = original if original.is_absolute() else source.parent / original
        original = original.resolve()
        if not original.exists():
            raise ValueError(f"보고서의 연결 자료를 찾을 수 없습니다: {original}")
        relative = Path(os.path.relpath(original, destination.parent)).as_posix()
        address = quote(relative, safe="/._-~")
        if parts.fragment:
            address += "#" + parts.fragment
        return f"{label}({address})"

    return LINK.sub(replace, content)


def render_markdown(path: Path) -> str:
    powershell = shutil.which("pwsh")
    if powershell is None:
        raise ValueError(
            "보고서 발행에는 PowerShell 7이 필요합니다. 기존 보고서 열기는 가능합니다."
        )
    command = """
$ErrorActionPreference = 'Stop'
$OutputEncoding = [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$null = ConvertFrom-Markdown -InputObject ''
$reviewBuilder = [Markdig.MarkdownPipelineBuilder]::new()
[void][Markdig.MarkdownExtensions]::UseAdvancedExtensions($reviewBuilder)
[void][Markdig.MarkdownExtensions]::DisableHtml($reviewBuilder)
$reviewContent = Get-Content -Raw -Encoding utf8 -LiteralPath $env:REVIEW_MARKDOWN_PATH
[Console]::Write([Markdig.Markdown]::ToHtml($reviewContent, $reviewBuilder.Build()))
"""
    environment = {**os.environ, "REVIEW_MARKDOWN_PATH": str(path)}
    result = subprocess.run(
        [powershell, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", command],
        env=environment,
        capture_output=True,
        timeout=30,
        check=False,
    )
    if result.returncode:
        raise ValueError("보고서를 브라우저용 문서로 변환하지 못했습니다.")
    return result.stdout.decode("utf-8-sig")


def html_document(body: str, title: str, markdown_name: str) -> str:
    return f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data: file:">
<title>{html.escape(title)}</title>
<style>
:root {{color-scheme:light dark;--bg:#f5f6f8;--paper:#fff;--ink:#18212f;--muted:#596579;--line:#dce2ea;--accent:#245fa9}}
@media(prefers-color-scheme:dark) {{:root {{--bg:#121820;--paper:#19222e;--ink:#e7edf5;--muted:#aebbd0;--line:#344155;--accent:#8bbdff}}}}
* {{box-sizing:border-box}} body {{margin:0;background:var(--bg);color:var(--ink);font:16px/1.85 'Malgun Gothic',sans-serif}}
main {{max-width:1120px;margin:36px auto;padding:34px 42px;background:var(--paper);border:1px solid var(--line);border-radius:14px;overflow-wrap:anywhere}}
nav {{display:flex;justify-content:space-between;gap:16px;color:var(--muted);font-size:14px;padding-bottom:18px;border-bottom:1px solid var(--line)}}
h1 {{font-size:29px;line-height:1.45;margin:30px 0 18px}} h2 {{font-size:22px;margin-top:38px;padding-bottom:8px;border-bottom:1px solid var(--line)}}
h3 {{font-size:18px;margin-top:28px}} p,ul,ol {{margin:14px 0}} a {{color:var(--accent);text-underline-offset:3px}}
table {{display:block;overflow-x:auto;border-collapse:collapse;width:100%;margin:22px 0;font-size:14px}}
th,td {{border:1px solid var(--line);padding:10px 12px;text-align:left;vertical-align:top}} th {{background:var(--bg)}}
code {{font-family:Consolas,monospace;font-size:.92em;background:var(--bg);padding:2px 5px;border-radius:4px}} pre {{overflow:auto;padding:18px;background:var(--bg)}}
blockquote {{border-left:4px solid var(--accent);margin:20px 0;padding:4px 20px;color:var(--muted)}}
@media(max-width:700px) {{main {{margin:10px;padding:20px}} h1 {{font-size:24px}} nav {{flex-direction:column}}}}
@media print {{main {{margin:0;max-width:none;border:0;padding:0}} nav a {{display:none}} table {{display:table;font-size:11px}}}}
</style></head><body><main>
<nav><span>검토보고서 · {html.escape(title)}</span><a href="{quote(markdown_name)}">Markdown 원문</a></nav>
{body}
</main></body></html>
"""


def publish(run: Path, purpose: str) -> dict[str, str]:
    run = run.resolve()
    if not run.is_relative_to(RUNS.resolve()) or not run.is_dir():
        raise ValueError("이 프로젝트의 검토 실행 폴더를 지정하세요.")
    if purpose not in PURPOSE_LABELS:
        raise ValueError("보고서 목적을 feedback 또는 learning으로 지정하세요.")
    packet = json.loads((run / "packet.json").read_text(encoding="utf-8-sig"))
    stamp = datetime.strptime(packet["run_id"][:15], "%Y%m%d-%H%M%S")
    records = [item["record"] for item in packet["normal_records"]]
    if not records:
        raise ValueError("정상 판단기록의 검토 보고서만 발행합니다.")
    modes = {record["mode"] for record in records}
    styles = {record["trading_style"] for record in records}
    mode = (
        {"paper": "모의", "live": "실거래", "demo": "합성데모"}.get(next(iter(modes)), "기타")
        if len(modes) == 1
        else "혼합"
    )
    style = (
        {"day": "단타", "swing": "스윙"}.get(next(iter(styles)), "기타")
        if len(styles) == 1
        else "통합"
    )
    folder = REPORTS / stamp.strftime("%Y-%m-%d")
    folder.mkdir(parents=True, exist_ok=True)
    purpose_label = PURPOSE_LABELS[purpose]
    name = f"{stamp:%H-%M-%S}_{purpose_label}_{mode}_{style}_종합검토"
    markdown = folder / f"{name}.md"
    browser = folder / f"{name}.html"
    source = run / "final.md"
    before = digest(source)
    publication = run / "publication.json"
    previous = json.loads(publication.read_text(encoding="utf-8")) if publication.exists() else {}
    for path, key in ((markdown, "markdown_sha256"), (browser, "html_sha256")):
        if path.exists() and (not previous or digest(path) != previous.get(key)):
            raise ValueError(f"기존 보고서와 파일명이 겹치거나 수정된 보고서입니다: {path}")
    content = rebase_links(source.read_text(encoding="utf-8-sig"), source, markdown)
    temporary = folder / f".{name}.tmp.md"
    try:
        temporary.write_text(content, encoding="utf-8")
        body = render_markdown(temporary)
    finally:
        temporary.unlink(missing_ok=True)
    document = html_document(
        body,
        f"{stamp:%Y-%m-%d %H:%M:%S} · {purpose_label} · {mode} · {style}",
        markdown.name,
    )
    markdown.write_text(content, encoding="utf-8")
    browser.write_text(document, encoding="utf-8")
    if digest(source) != before:
        raise ValueError("발행 중 보관 원본이 변경되었습니다. 다시 확인하세요.")
    result = {
        "run_id": packet["run_id"],
        "purpose": purpose,
        "source": str(source),
        "source_sha256": before,
        "markdown": str(markdown),
        "markdown_sha256": digest(markdown),
        "html": str(browser),
        "html_sha256": digest(browser),
    }
    publication.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result


def latest_report(root: Path = REPORTS) -> Path:
    candidates: list[tuple[datetime, Path]] = []
    for path in root.glob("????-??-??/*_종합검토.html"):
        match = REPORT_NAME.fullmatch(path.name)
        if match is None or not path.with_suffix(".md").is_file():
            continue
        try:
            stamp = datetime.strptime(
                path.parent.name + " " + ":".join(match.groups()), "%Y-%m-%d %H:%M:%S"
            )
        except ValueError:
            continue
        candidates.append((stamp, path))
    if not candidates:
        raise ValueError("아직 검토보고서가 없습니다. 판단기록 검토 후 다시 열어 주세요.")
    return max(candidates, key=lambda item: (item[0], item[1].name))[1].resolve()


def main() -> int:
    parser = argparse.ArgumentParser(description="검토보고서 발행 및 최근 보고서 열기")
    commands = parser.add_subparsers(dest="command", required=True)
    publication = commands.add_parser("publish")
    publication.add_argument("--run-dir", required=True, type=Path)
    publication.add_argument("--purpose", required=True, choices=PURPOSE_LABELS)
    opening = commands.add_parser("open")
    opening.add_argument("--print-path", action="store_true")
    arguments = parser.parse_args()
    try:
        if arguments.command == "publish":
            print(
                json.dumps(
                    publish(arguments.run_dir, arguments.purpose),
                    ensure_ascii=False,
                    indent=2,
                )
            )
        else:
            path = latest_report()
            if arguments.print_path:
                print(path)
            elif sys.platform == "win32":
                os.startfile(str(path))
            else:
                webbrowser.open(path.as_uri())
        return 0
    except (ValueError, OSError, KeyError, subprocess.TimeoutExpired) as exc:
        print(f"검토보고서를 열거나 발행하지 못했습니다: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    raise SystemExit(main())

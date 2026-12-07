import subprocess
import sys
import tkinter as tk

import httpx
import pytest
from dotenv import dotenv_values

from us_trader import cli
from us_trader.config import Settings
from us_trader.credentials import CredentialDialog
from us_trader.domain import TradingError
from us_trader.toss import Toss


@pytest.fixture(scope="module")
def gui_root():
    root = tk.Tk()
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture
def dialog(gui_root):
    window = tk.Toplevel(gui_root)
    window.withdraw()
    yield CredentialDialog(window)
    window.destroy()


def test_paste_button_shows_masked_input_and_accepts_both_fields(dialog, monkeypatch):
    clipboard = iter([" fixture-id ", "fixture-secret"])
    monkeypatch.setattr(dialog.root, "clipboard_get", lambda: next(clipboard))
    for index in range(2):
        dialog.paste(index)
        assert dialog.entries[index].cget("show")
        assert dialog.input_states[index].get() == "입력됨"
    dialog.accept()
    assert dialog.result == ("fixture-id", "fixture-secret")


def test_empty_clipboard_or_control_characters_keep_dialog_open(dialog, monkeypatch):
    def missing_clipboard():
        raise tk.TclError("not text")

    monkeypatch.setattr(dialog.root, "clipboard_get", missing_clipboard)
    dialog.paste(0)
    assert "복사" in dialog.message.get()
    dialog.values[0].set("fixture-id")
    dialog.values[1].set("\x16")
    dialog.accept()
    assert dialog.result is None


def test_console_credentials_do_not_require_tkinter():
    code = """
import builtins
real_import = builtins.__import__
def without_tk(name, *args, **kwargs):
    if name == "tkinter" or name.startswith("tkinter."):
        raise ImportError("tk unavailable in fixture")
    return real_import(name, *args, **kwargs)
builtins.__import__ = without_tk
from us_trader import cli
from us_trader import credentials
answers = iter(["fixture-id", "fixture-secret"])
credentials.getpass.getpass = lambda prompt: next(answers)
assert credentials.read_credentials(console=True) == ("fixture-id", "fixture-secret")
assert cli.parser().parse_args(["configure", "--console"]).console is True
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("authorized", [True, False])
def test_configure_saves_only_successful_read_only_connection(
    tmp_path, monkeypatch, capsys, authorized
):
    monkeypatch.chdir(tmp_path)
    env = tmp_path / ".env"
    original = "OLLAMA_MODEL='kept-model'\nTOSS_CLIENT_ID='previous'\n"
    env.write_text(original, encoding="utf-8")
    monkeypatch.setattr(cli, "read_credentials", lambda **kwargs: ("fixture-id", "fixture-secret"))
    requests = []

    def handler(request):
        requests.append((request.method, request.url.path))
        if request.url.path == "/oauth2/token":
            return (
                httpx.Response(200, json={"access_token": "fixture", "expires_in": 86400})
                if authorized
                else httpx.Response(401, json={"error": "invalid_client"})
            )
        if request.url.path == "/api/v1/accounts":
            result = [{"accountSeq": 7, "accountType": "BROKERAGE", "accountNo": "12345678"}]
        elif request.url.path == "/api/v1/buying-power":
            result = {"currency": "USD", "cashBuyingPower": "77"}
        elif request.url.path == "/api/v1/holdings":
            result = {"items": []}
        else:
            raise AssertionError("Unexpected endpoint")
        return httpx.Response(200, json={"result": result})

    monkeypatch.setattr(
        cli,
        "Toss",
        lambda settings: Toss(
            settings, client=httpx.Client(transport=httpx.MockTransport(handler)), throttle=False
        ),
    )
    settings = Settings(data_dir=tmp_path / "data")
    if authorized:
        assert cli.configure(settings) == 0
        saved = dotenv_values(env)
        assert saved["TOSS_CLIENT_ID"] == "fixture-id"
        assert saved["TOSS_CLIENT_SECRET"] == "fixture-secret"
        assert saved["TOSS_ACCOUNT_SEQ"] == "7"
        assert saved["OLLAMA_MODEL"] == "kept-model"
    else:
        with pytest.raises(TradingError):
            cli.configure(settings)
        assert env.read_text(encoding="utf-8") == original
    output = capsys.readouterr()
    assert "fixture-secret" not in output.out + output.err
    assert "fixture-id" not in output.out + output.err
    assert all(method == "GET" or path == "/oauth2/token" for method, path in requests)

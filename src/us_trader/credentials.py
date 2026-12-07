from __future__ import annotations

import getpass
import sys
from functools import partial
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import tkinter as tk

from .domain import TradingError


class CredentialDialog:
    def __init__(self, root: tk.Tk | tk.Toplevel) -> None:
        import tkinter as tk
        from tkinter import ttk

        self.root = root
        self.result: tuple[str, str] | None = None
        self.values = [tk.StringVar(root), tk.StringVar(root)]
        self.input_states = [tk.StringVar(root, "비어 있음"), tk.StringVar(root, "비어 있음")]
        self.message = tk.StringVar(root)
        self.revealed = tk.BooleanVar(root, False)
        root.title("토스증권 연결 설정")
        root.resizable(False, False)
        panel = ttk.Frame(root, padding=24)
        panel.grid(sticky="nsew")
        ttk.Label(panel, text="토스증권 Open API 키 입력", font=("맑은 고딕", 14, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 10)
        )
        ttk.Label(
            panel,
            text="토스증권 설정에서 복사한 뒤 붙여넣기를 누르세요.\n입력 후에는 계좌 조회로 연결만 확인합니다.",
        ).grid(row=1, column=0, columnspan=3, sticky="w", pady=(0, 16))
        self.entries: list[ttk.Entry] = []
        for index, label in enumerate(("Client ID", "Client Secret")):
            row = 2 + index * 2
            ttk.Label(panel, text=label).grid(row=row, column=0, sticky="w", pady=(8, 4))
            ttk.Label(panel, textvariable=self.input_states[index]).grid(
                row=row, column=1, columnspan=2, sticky="e"
            )
            entry = ttk.Entry(panel, textvariable=self.values[index], show="*", width=52)
            entry.bind("<Return>", lambda _event: self.accept())
            entry.grid(row=row + 1, column=0, columnspan=2, sticky="ew", padx=(0, 8))
            self.entries.append(entry)
            ttk.Button(panel, text="붙여넣기", command=partial(self.paste, index)).grid(
                row=row + 1, column=2
            )
            self.values[index].trace_add("write", partial(self._input_changed, index))
        ttk.Checkbutton(
            panel, text="입력값 보기", variable=self.revealed, command=self._visibility
        ).grid(row=6, column=0, columnspan=3, sticky="w", pady=(12, 6))
        ttk.Label(panel, textvariable=self.message, wraplength=480).grid(
            row=7, column=0, columnspan=3, sticky="w", pady=(4, 10)
        )
        cancel = ttk.Button(panel, text="취소", command=root.quit)
        cancel.grid(row=8, column=1, sticky="e", padx=8)
        cancel.bind("<Return>", lambda _event: root.quit())
        submit = ttk.Button(panel, text="다음: 연결 확인", command=self.accept)
        submit.grid(row=8, column=2)
        submit.bind("<Return>", lambda _event: self.accept())
        root.protocol("WM_DELETE_WINDOW", root.quit)
        root.bind("<Escape>", lambda _event: root.quit())
        self.entries[0].focus_set()

    def _input_changed(self, index: int, *_args: str) -> None:
        self.input_states[index].set("입력됨" if self.values[index].get().strip() else "비어 있음")

    def _visibility(self) -> None:
        for entry in self.entries:
            entry.configure(show="" if self.revealed.get() else "*")

    def paste(self, index: int) -> None:
        import tkinter as tk

        try:
            value = self.root.clipboard_get().strip()
        except tk.TclError:
            self.message.set("복사된 텍스트가 없습니다. 토스의 복사 버튼을 먼저 누르세요.")
            return
        self.values[index].set(value)
        self.message.set("")
        self.entries[index].focus_set()

    def accept(self) -> None:
        client_id, client_secret = (value.get().strip() for value in self.values)
        if not client_id or not client_secret:
            self.message.set("Client ID와 Client Secret을 둘 다 입력하세요.")
            return
        if any(not char.isprintable() or char.isspace() for char in client_id + client_secret):
            self.message.set(
                "키에 공백이나 제어 문자가 있습니다. 각 복사 버튼으로 다시 복사하세요."
            )
            return
        self.result = (client_id, client_secret)
        self.root.quit()


def read_credentials(*, console: bool = False) -> tuple[str, str]:
    if console or sys.platform != "win32":
        print("키를 붙여넣어도 화면에는 표시되지 않습니다. 붙여넣은 뒤 Enter를 누르세요.")
        return getpass.getpass("Client ID: ").strip(), getpass.getpass("Client Secret: ").strip()
    try:
        import tkinter as tk
    except ImportError as exc:
        raise TradingError(
            "입력창 구성 요소가 없습니다. configure --console 명령을 사용하세요."
        ) from exc
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise TradingError(
            "키 입력창을 열지 못했습니다. configure --console 명령으로 콘솔 입력을 사용할 수 있습니다."
        ) from exc
    try:
        dialog = CredentialDialog(root)
        root.mainloop()
        if dialog.result is None:
            raise TradingError("토스 연결 설정을 취소했습니다. 기존 설정은 유지합니다.")
        return dialog.result
    finally:
        root.destroy()

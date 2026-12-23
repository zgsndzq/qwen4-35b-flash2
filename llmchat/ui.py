#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Input and display; prompt_toolkit is optional."""

import os
import sys
import time

from log import log

EXIT_CMDS = ("quit", "exit", "q", "/quit", "/exit")
CLEAR_CMDS = ("clear", "/clear", "cls", "/cls")
IMG_CMDS = ("/img", "/image")          # always with a slash: "img ..." is a normal sentence
MEM_CMDS = ("/mem", "/memory")         # likewise: "memory is cheap here" stays a sentence
PASTE_CMDS = ("/paste",)
END_CMDS = ("/end", ":::end")

# Force UTF-8 when redirected: cp936 mangles non-ASCII. A real TTY is left alone.
if not sys.stdout.isatty():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

try:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.history import InMemoryHistory
    HAS_TUI = True
except ImportError:
    HAS_TUI = False


# The clipboard goes through the Win32 API, not the terminal's own copy mode: Windows Terminal's settings.json and the
# console's QuickEdit are per-PC state (a C: cleanup took them here, and selecting text stopped copying).  The keys this
# project documents then work on any console, and nothing depends on how the terminal is configured.
_CF_UNICODETEXT = 13
_GMEM_MOVEABLE = 0x0002


def _clip_api():
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes
        user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32
        user32.OpenClipboard.argtypes = [wintypes.HWND]
        user32.GetClipboardData.restype = wintypes.HANDLE
        user32.SetClipboardData.argtypes = [wintypes.UINT, wintypes.HANDLE]
        kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
        kernel32.GlobalAlloc.argtypes = [wintypes.UINT, ctypes.c_size_t]
        kernel32.GlobalLock.restype = wintypes.LPVOID
        kernel32.GlobalLock.argtypes = [wintypes.HGLOBAL]
        kernel32.GlobalUnlock.argtypes = [wintypes.HGLOBAL]
        return ctypes, user32, kernel32
    except Exception:                                   # no ctypes, or no Win32: the keys stay unbound
        return None


def clip_copy(text: str) -> bool:
    """Put `text` on the Windows clipboard. True when it got there."""
    api = _clip_api()
    if api is None or text is None:
        return False
    ctypes, user32, kernel32 = api
    data = text.encode("utf-16-le") + b"\x00\x00"
    if not user32.OpenClipboard(None):
        return False
    try:
        user32.EmptyClipboard()
        handle = kernel32.GlobalAlloc(_GMEM_MOVEABLE, len(data))
        if not handle:
            return False
        ptr = kernel32.GlobalLock(handle)
        if not ptr:
            return False
        try:
            ctypes.memmove(ptr, data, len(data))
        finally:
            kernel32.GlobalUnlock(handle)
        return bool(user32.SetClipboardData(_CF_UNICODETEXT, handle))   # the clipboard owns the block after this
    finally:
        user32.CloseClipboard()


def clip_paste() -> str:
    """The Windows clipboard's text ("" when there is none)."""
    api = _clip_api()
    if api is None:
        return ""
    ctypes, user32, kernel32 = api
    if not user32.OpenClipboard(None):
        return ""
    try:
        handle = user32.GetClipboardData(_CF_UNICODETEXT)
        if not handle:
            return ""
        ptr = kernel32.GlobalLock(handle)
        if not ptr:
            return ""
        try:
            return ctypes.wstring_at(ptr)
        finally:
            kernel32.GlobalUnlock(handle)
    finally:
        user32.CloseClipboard()


def _make_bindings():
    """Enter submits, Ctrl+J / Esc+Enter insert a newline; the clipboard keys do not depend on the
    terminal: Ctrl+Insert copies (the selection, or the whole prompt when nothing is selected), Shift+Insert or Ctrl+V
    pastes."""
    from prompt_toolkit.filters import emacs_insert_mode, vi_insert_mode
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.key_binding.bindings.named_commands import get_by_name

    kb = KeyBindings()
    insert = vi_insert_mode | emacs_insert_mode

    @kb.add("enter", filter=insert)
    def _accept(event):
        get_by_name("accept-line").call(event)

    @kb.add("escape", "enter")
    @kb.add("c-j")
    def _newline(event):
        event.current_buffer.insert_text("\n")

    @kb.add("c-insert")
    def _copy(event):
        buf = event.current_buffer
        sel = buf.document.selection
        text = buf.document.text[sel.start:sel.end] if sel else buf.text
        if not text:
            return
        ok = clip_copy(text)
        if hasattr(event.app, "print_text"):
            event.app.print_text(f"\n[copied {len(text)} characters]\n" if ok else
                                 "\n[the clipboard did not take it: use the terminal's own copy]\n")

    @kb.add("s-insert")
    @kb.add("c-v")
    def _paste(event):
        text = clip_paste()
        if text:
            text = text.replace("\r\n", "\n").replace("\r", "\n")
            event.current_buffer.insert_text(text)

    return kb


def new_session():
	# mouse_support stays off on purpose: prompt_toolkit's mouse tracking eats the
	# console's own drag-select, so a click would pause the output and Ctrl+C would
	# be the only way back. Without it the terminal selects text natively, and the
	# key bindings above still give Ctrl+Insert / Shift+Insert.
	return PromptSession(multiline=True, history=InMemoryHistory(),
	                     key_bindings=_make_bindings(), mouse_support=False)


#: set when the multi-line prompt could not start (chat.py): every read is single-line from then on, never a second try
PLAIN = False



def _read_plain(prompt="you> "):
    """No TUI: one line, or /paste followed by lines until /end."""
    line = input(prompt).strip()
    if line.lower() not in PASTE_CMDS:
        return line
    log.raw("paste mode: paste, then a single /end line to finish (blank lines kept)")
    lines = []
    while True:
        part = input("... ")
        if part.strip() in END_CMDS:
            break
        lines.append(part)
    return "\n".join(lines).strip("\n") if lines else ""


def read_user(session=None, prompt="you> "):
    """Single entry point: TUI multiline when available, /paste otherwise."""
    if PLAIN or session is None and not (HAS_TUI and sys.stdin.isatty()):
        return _read_plain(prompt)
    ps = session or new_session()
    while True:
        text = ps.prompt(prompt)
        if text.strip():
            return text


def stream_printer(hide_thinking=False, interval=0.05):
    """on_delta(kind, text); the returned callable carries .streamed and .flush().

    Deltas are coalesced for `interval` seconds instead of one write+flush per token:
    thinking text has no newlines, so every flush forces the console to re-wrap and
    repaint one ever-growing line. With 8 threads busy on the CPU experts that shows
    up as the "fast for a second, then a short freeze" stutter. Server-side per-token
    time is flat (~40 ms), so the cost is purely rendering.
    """
    st = {"thinking": False, "content": False}
    buf = []
    last = [0.0]

    def flush(force=False):
        if not buf:
            return
        now = time.monotonic()
        if not force and now - last[0] < interval:
            return
        log.raw("".join(buf))
        buf.clear()
        last[0] = now

    def on_delta(kind, text):
        if kind == "thinking":
            st["content"] = False
            if hide_thinking:
                if not st["thinking"]:
                    buf.append("\n[thinking...]")
                    st["thinking"] = True
                return flush()
            if not st["thinking"]:
                buf.append("\n[thinking] ")
                st["thinking"] = True
        else:
            st["thinking"] = False
            if not st["content"]:
                buf.append("\n\n[answer] ")
                st["content"] = True
        buf.append(text)
        flush()

    on_delta.streamed = st
    on_delta.flush = lambda: flush(True)
    return on_delta


def meta(text):
    """Session meta command -> 'exit' / 'clear' / 'img' / 'mem' / None (None = send it)."""
    t = (text or "").strip().lower()
    if t in EXIT_CMDS:
        return "exit"
    if t in CLEAR_CMDS:
        return "clear"
    if t and t.split(maxsplit=1)[0] in IMG_CMDS:
        return "img"
    if t and t.split(maxsplit=1)[0] in MEM_CMDS:
        return "mem"
    return None

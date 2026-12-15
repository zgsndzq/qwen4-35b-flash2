#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""One prompt -> one answer -> one HTML file -> one browser tab.

    test.bat                                             # the chess prompt, runtime/out/chess.html
    python render_html.py --prompt "..." --out out/x.html
    python render_html.py --no-open                      # write it, do not open a browser

Nothing here decides how the model should be called. The request is built the
way llmchat builds it: src/llmchat/client.py, with the sampling and the
effort from src/llmchat/config.json, and every key left at null simply not
sent (the server's own default then applies). There is no max_tokens here:
llmchat sends none either, so the answer runs to EOS or to the context room.

Every run is a new session. Before the prompt the server's slot is erased
(POST /slots/0?action=erase, what llmchat's /clear does), so no KV, no
checkpoint and no draft state survives from the run before; a repeated run
cannot drift on top of the last one. Nothing is saved back, either: no session
archive, no slot file.

The answer is unwrapped (markdown fence stripped, from <!DOCTYPE/<html on) so a
model that chats around its code still lands a clean file.
"""

import argparse
import json
import re
import sys
import time
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
LLMCHAT = HERE.parent / "llmchat"        # src/llmchat, sitting next to runtime/
sys.path.insert(0, str(LLMCHAT))

import client as chat_client      # noqa: E402  (the same module llmchat's turn() calls)
import session as chat_session    # noqa: E402

DEFAULT_PROMPT = ("画一个中国象棋的布局棋盘，用html+css+js，不能用svg和canvas，"
                  "只能用纯粹的html+css+js来生成")

CONFIG = LLMCHAT / "config.json"


def chat_config() -> dict:
	"""src/llmchat/config.json as llmchat reads it; {} when it is missing."""
	try:
		return json.loads(CONFIG.read_text(encoding="utf-8"))
	except (OSError, ValueError):
		return {}


def _think(value):
	""""server" (llmchat's default) means "say nothing and use the server's own"."""
	return value if isinstance(value, bool) else None


class Progress:
	"""The on_delta llmchat's Client.chat takes: counts characters, prints a heartbeat."""

	def __init__(self, quiet=False):
		self.chars = 0
		self.used = False
		self.quiet = quiet

	def __call__(self, kind, text):
		if kind != "content":
			return                      # the thinking block is not part of the page
		self.chars += len(text)
		self.used = True
		if not self.quiet and self.chars // 2000 != (self.chars - len(text)) // 2000:
			sys.stdout.write(f"\r[test] {self.chars} characters ...")
			sys.stdout.flush()

	def flush(self):
		if self.used and not self.quiet:
			sys.stdout.write("\r" + " " * 40 + "\r")
			sys.stdout.flush()


def unwrap(text: str) -> str:
	"""The HTML inside an answer: the fenced block if there is one, else from <!DOCTYPE/<html on, else wrapped."""
	text = (text or "").strip()
	if not text:
		return ""
	blocks = re.findall(r"```[a-zA-Z0-9]*\s*\n(.*?)```", text, re.S)
	for block in blocks:
		if "<" in block and ">" in block:
			text = block
			break
	m = re.search(r"<!DOCTYPE|<!doctype|<html|<HTML", text)
	if m:
		html = text[m.start():]
		html = re.sub(r"\n```+\s*$", "", html).strip()
		return html + ("\n" if html.endswith("</html>") else "")
	# no document skeleton: wrap what we got, so the file still opens and renders
	if "<" in text and ">" in text:
		return ("<!DOCTYPE html>\n<html lang=\"zh-CN\">\n<head>\n<meta charset=\"utf-8\">\n"
				f"<title>generated</title>\n</head>\n<body>\n{text}\n</body>\n</html>\n")
	return ""


def main(argv=None) -> int:
	cfg = chat_config()
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("--base-url", default=cfg.get("base_url") or "http://127.0.0.1:18080")
	ap.add_argument("--prompt", default=DEFAULT_PROMPT)
	ap.add_argument("--out", default=str(HERE / "out" / "chess.html"))
	ap.add_argument("--timeout", type=float, default=cfg.get("timeout") or 1800.0,
	                help="seconds of silence before giving up (config.json's timeout)")
	ap.add_argument("--keep-session", action="store_true",
	                help="do not erase the server's slot first (the default is a fresh session)")
	ap.add_argument("--no-open", action="store_true", help="write the file, do not open a browser")
	ap.add_argument("--quiet", action="store_true")
	ns = ap.parse_args(argv)

	base = ns.base_url.rstrip("/")
	chat_session.apply_profile(base)                # name the slot files after the port, as llmchat does
	engine = chat_client.Client(base, ns.timeout)

	ok, model, err = engine.probe()
	if not ok:
		print(f"[test] no server at {base} ({err}); start llmserver.bat first")
		return 3

	messages = []
	sys_file = (cfg.get("sys_file") or "").strip()
	if sys_file and Path(sys_file).is_file():
		messages.append({"role": "system", "content": Path(sys_file).read_text(encoding="utf-8")})
	messages.append({"role": "user", "content": ns.prompt})

	if not ns.keep_session:
		# llmchat's /clear does session_clear() -> POST /slots/0?action=erase.  This server
		# answers save|restore only (slot_action in serve/server.py), so the call is tried and
		# its refusal reported instead of pretended away.  It costs nothing when it is absent:
		# every request below carries its own prompt and nothing else, no slot is restored, and
		# the profile runs with --conversation-cache-mib 0, so no conversation is parked either.
		erased = engine.slot("erase")
		if not ns.quiet:
			if erased is not None:
				print("[test] slot erased: this run starts a fresh session")
			else:
				print("[test] no slot to erase (the server keeps none); the prompt carries no history")

	if not ns.quiet:
		print(f"[test] server {base} | model {model or '(unnamed)'}")
		print(f"[test] prompt: {ns.prompt}")

	req = chat_client.ChatRequest(
		messages,
		temperature=cfg.get("temp"),
		max_tokens=cfg.get("max_tokens"),          # null in config.json -> not sent (llmchat's default)
		think=_think(cfg.get("think")),
		effort=cfg.get("effort"),
		top_p=cfg.get("top_p"),
		top_k=cfg.get("top_k"),
		min_p=cfg.get("min_p"),
		presence_penalty=cfg.get("presence_penalty"),
	)
	progress = Progress(ns.quiet)
	t0 = time.time()
	try:
		reasoning, content, timings = engine.chat(req, progress)
	except ConnectionError as e:
		print(f"[test] the request failed: {e}")
		return 3
	secs = time.time() - t0

	html = unwrap(content)
	if not html:
		print(f"[test] the answer held no HTML ({len(content)} characters of text)")
		return 4

	out = Path(ns.out)
	out.parent.mkdir(parents=True, exist_ok=True)
	out.write_text(html, encoding="utf-8")

	tok = int(timings.get("predicted_n") or 0)
	rate = f", {tok / secs:.1f} tok/s" if tok and secs else ""
	if not ns.quiet:
		print(f"[test] {len(html)} characters ({len(html.splitlines())} lines) in {secs:.1f} s{rate}")
		if reasoning:
			print(f"[test] thinking: {len(reasoning)} characters (dropped)")
		print(f"[test] saved {out}")

	if not ns.no_open:
		uri = out.resolve().as_uri()
		if not ns.quiet:
			print(f"[test] opening {uri}")
		webbrowser.open(uri)
	return 0


if __name__ == "__main__":
	sys.exit(main())

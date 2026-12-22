#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""1..N prompts -> N answers -> N HTML files -> a speed report.

    test.bat                                              # 1 stream: the chess prompt, out/chess.html
    test-parallel.bat                                     # 2 streams, the SAME prompt, out/chess-p1.html / -p2.html
    python render_html.py --n 4 --no-open                 # 4 streams
    python render_html.py --prompt "..." --out out/x.html

One stream is simply --n 1 of the same code: every stream uses the identical
prompt, llmchat client and config.json, so the tok/s numbers are comparable.
Streams run together in threads, each timed on its own; the engine's predicted_n
gives each stream's tok/s and the total gives aggregate throughput.  So a single
test.bat run and a parallel run exercise exactly the same path.

Nothing here decides how the model is called. The request is built the way
llmchat builds it: src/llmchat/client.py, with the sampling and the effort from
src/llmchat/config.json, and every key left at null simply not sent (the
server's own default then applies). There is no max_tokens here either: llmchat
sends none, so the answer runs to EOS or to the context room.

Every run is a new session: before the prompts the server's slot is erased
(POST /slots/0?action=erase, what llmchat's /clear does). Nothing is saved back.
"""

import argparse
import concurrent.futures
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

	def __init__(self, quiet=False, tag=""):
		self.chars = 0
		self.used = False
		self.quiet = quiet
		self.tag = tag

	def __call__(self, kind, text):
		if kind != "content":
			return                      # the thinking block is not part of the page
		self.chars += len(text)
		self.used = True
		if not self.quiet and self.chars // 2000 != (self.chars - len(text)) // 2000:
			sys.stdout.write(f"\r[test{self.tag}] {self.chars} characters ...")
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


def run_one(i: int, n: int, base: str, cfg: dict, ns) -> dict:
	"""One stream (i is 1-based). Returns a result dict, never raises."""
	tag = f"/{i}" if n > 1 else ""
	chat_session.apply_profile(base)               # name the slot files after the port, as llmchat does
	engine = chat_client.Client(base, ns.timeout)

	messages = []
	sys_file = (cfg.get("sys_file") or "").strip()
	if sys_file and Path(sys_file).is_file():
		messages.append({"role": "system", "content": Path(sys_file).read_text(encoding="utf-8")})
	messages.append({"role": "user", "content": ns.prompt})

	if not ns.keep_session:
		# llmchat's /clear does session_clear() -> POST /slots/0?action=erase.  This server
		# answers save|restore only, so the call is tried and its refusal reported.  It costs
		# nothing when absent: every request carries its own prompt and no slot is restored.
		erased = engine.slot("erase")
		if not ns.quiet:
			if erased is not None:
				print(f"[test{tag}] slot erased: this run starts a fresh session")
			else:
				print(f"[test{tag}] no slot to erase (the server keeps none); the prompt carries no history")

	req = chat_client.ChatRequest(
		messages,
		temperature=cfg.get("temp"),
		max_tokens=None,          # full page to EOS, as this script is designed; do NOT inherit llmchat chat's
		                          # max_tokens (config.json now sets 8 for short chat replies -> empty HTML here)
		think=_think(cfg.get("think")),
		effort=cfg.get("effort"),
		top_p=cfg.get("top_p"),
		top_k=cfg.get("top_k"),
		min_p=cfg.get("min_p"),
		presence_penalty=cfg.get("presence_penalty"),
	)
	progress = Progress(ns.quiet, tag)
	t0 = time.time()
	try:
		reasoning, content, timings = engine.chat(req, progress)
	except Exception as e:
		return {"i": i, "error": str(e)}
	secs = time.time() - t0
	tok = int(timings.get("predicted_n") or 0)
	return {"i": i, "content": content, "reasoning": reasoning,
	        "secs": secs, "tok": tok, "tok_s": tok / secs if secs else 0.0}


def main(argv=None) -> int:
	cfg = chat_config()
	ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
	ap.add_argument("--n", type=int, default=1, help="concurrent streams (default 1; 1 is the plain single test)")
	ap.add_argument("--base-url", default=cfg.get("base_url") or "http://127.0.0.1:18080")
	ap.add_argument("--prompt", default=DEFAULT_PROMPT)
	ap.add_argument("--out", default=None,
	                help="output path; {n} is replaced by the stream number (default out/chess.html for 1, "
	                     "out/chess-p{n}.html for more)")
	ap.add_argument("--timeout", type=float, default=cfg.get("timeout") or 1800.0,
	                help="seconds of silence before giving up (config.json's timeout)")
	ap.add_argument("--keep-session", action="store_true",
	                help="do not erase the server's slot first (the default is a fresh session)")
	ap.add_argument("--no-open", action="store_true", help="write the file, do not open a browser")
	ap.add_argument("--quiet", action="store_true")
	ns = ap.parse_args(argv)
	if ns.n < 1:
		print("[test] --n must be >= 1")
		return 2
	if ns.out is None:
		ns.out = str(HERE / "out" / ("chess.html" if ns.n == 1 else "chess-p{n}.html"))

	base = ns.base_url.rstrip("/")
	probe = chat_client.Client(base, ns.timeout)
	ok, model, err = probe.probe()
	if not ok:
		print(f"[test] no server at {base} ({err}); start llmserver.bat first")
		return 3
	if not ns.quiet:
		print(f"[test] {ns.n} stream(s) | server {base} | model {model or '(unnamed)'}")
		print(f"[test] prompt: {ns.prompt}")

	t_start = time.time()
	with concurrent.futures.ThreadPoolExecutor(max_workers=ns.n) as pool:
		futures = [pool.submit(run_one, i, ns.n, base, cfg, ns) for i in range(1, ns.n + 1)]
		results = [f.result() for f in futures]
	wall = time.time() - t_start

	good = [r for r in results if "error" not in r]
	failed = [r for r in results if "error" in r]
	if not good:
		print(f"[test] all {ns.n} requests failed: {failed[0]['error']}")
		return 4

	paths = []
	for r in results:
		tag = f"/{r['i']}" if ns.n > 1 else ""
		if "error" in r:
			print(f"[test{tag}] request failed: {r['error']}")
			continue
		html = unwrap(r["content"])
		if not html:
			print(f"[test{tag}] the answer held no HTML ({len(r['content'])} characters of text)")
			continue
		out = Path(ns.out.format(n=r["i"]) if ("{n}" in ns.out or ns.n > 1) else ns.out)
		out.parent.mkdir(parents=True, exist_ok=True)
		out.write_text(html, encoding="utf-8")
		paths.append(out)
		rate = f", {r['tok_s']:.1f} tok/s" if r["tok"] else ""
		if not ns.quiet:
			print(f"[test{tag}] {len(html)} characters ({len(html.splitlines())} lines) "
			      f"in {r['secs']:.1f} s ({r['tok']} tok{rate})")
			if r["reasoning"]:
				print(f"[test{tag}] thinking: {len(r['reasoning'])} characters (dropped)")
			print(f"[test{tag}] saved {out}")

	total_tok = sum(r.get("tok", 0) for r in good)
	if ns.n > 1 and not ns.quiet:
		print(f"[test] ==== {ns.n} streams: wall {wall:.1f}s | tokens {total_tok} | "
		      f"aggregate {total_tok / wall:.1f} tok/s ====")
	if failed:
		print(f"[test] {len(failed)} of {ns.n} requests failed")
		return 1

	if not ns.no_open and paths:
		for out in paths:                      # one browser tab per answer
			uri = out.resolve().as_uri()
			if not ns.quiet:
				print(f"[test] opening {uri}")
			webbrowser.open(uri)
	return 0


if __name__ == "__main__":
	sys.exit(main())

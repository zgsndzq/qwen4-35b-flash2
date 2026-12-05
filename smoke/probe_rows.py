import json, urllib.request

BASE = "http://127.0.0.1:18081/v1/chat/completions"
MODEL = "qwen4-35b-a3b-loop-t3-iq4"


def ask(messages, max_tokens=160, thinking=False):
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
    }
    if not thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(BASE, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.load(r)
    t = d.get("timings", {})
    msg = d["choices"][0]["message"]
    return (msg.get("content") or ""), t.get("predicted_per_second"), d["choices"][0].get("finish_reason")


# A long prompt: the multi-row prefill path only runs when a call covers many tokens.
filler = (
    "The following notes describe a small warehouse. "
    "Rack A holds 12 boxes of cables, 7 boxes of adapters and 3 boxes of spare fans. "
    "Rack B holds 5 boxes of cables, 21 boxes of adapters and 9 boxes of labels. "
    "Rack C holds 18 boxes of fans, 2 boxes of labels and 4 boxes of adapters. "
    "Every box of cables weighs 6 kg, an adapter box weighs 2 kg, a fan box weighs 3 kg, "
    "and a label box weighs 1 kg. "
)
question = (
    "Using only the notes above, compute the total weight of each rack and tell me which rack is "
    "heaviest. Show the numbers you used, then the answer."
)

print("=== long prompt (multi-row prefill) ===")
a, sp, fin = ask([{"role": "user", "content": filler + question}], max_tokens=220)
print("tok/s", sp, "finish", fin)
print(a[:600])

print("\n=== multi-turn follow-up ===")
msgs = [
    {"role": "user", "content": filler + question},
    {"role": "assistant", "content": a},
    {"role": "user", "content": "Now list only the three rack totals, one per line, nothing else."},
]
a2, sp2, fin2 = ask(msgs, max_tokens=80)
print("tok/s", sp2, "finish", fin2)
print(a2[:300])

print("\n=== short chat, thinking off ===")
a3, sp3, _ = ask([{"role": "user", "content": "你好"}], max_tokens=60)
print("tok/s", sp3, "|", a3[:120])

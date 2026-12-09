"""A stand-in "model" for testing the rollout path without a real model or API key.

It speaks just enough of the OpenAI chat-completions API for `vf-run`, reads the case out of the prompt,
and answers with a simple transparent heuristic. It is a plumbing test, not a baseline.

    python3 tools/stub_model.py 8089
    STUB_KEY=x vf-run aml-alert-triage -n 20 -r 1 -m stub --client.base-url http://127.0.0.1:8089/v1 --client.api-key-var STUB_KEY
"""
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def decide(prompt: str) -> str:
    try:
        state = json.loads(prompt.split("Account activity:")[1])
        ins = [leg for leg in state["legs"] if leg["direction"] == "IN"]
        outs = [leg for leg in state["legs"] if leg["direction"] == "OUT"]
        t_in = sum(leg["amount_ngn"] for leg in ins) or 1.0
        out_ratio = sum(leg["amount_ngn"] for leg in outs) / t_in
        payers = len({leg["counterparty"] for leg in ins})
        if state["account_age_days"] < 60 and payers >= 4 and out_ratio > 0.5:
            ans = (0.85, "MULE", "alert")
        elif out_ratio > 0.9 and len(ins) <= 2:
            ans = (0.8, "LAYERING", "alert")
        elif len(ins) >= 3 and out_ratio > 0.8:
            ans = (0.6, "STRUCTURING", "escalate")
        else:
            ans = (0.1, "NONE", "clear")
    except Exception:
        ans = (0.5, "NONE", "escalate")
    return json.dumps({"alert_probability": ans[0], "typology": ans[1], "action": ans[2]})


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        sys.stderr.write("stub %s %s\n" % (self.command, self.path))

    def do_GET(self):
        body = json.dumps({"object": "list", "data": [{"id": "stub", "object": "model"}]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0) or b"{}")
        text = ""
        for m in req.get("messages", []):
            if m.get("role") == "user":
                c = m.get("content")
                text = c if isinstance(c, str) else " ".join(p.get("text", "") for p in c if isinstance(p, dict))
        reply = decide(text)
        base = {"id": "stub-1", "created": int(time.time()), "model": req.get("model", "stub")}
        if req.get("stream"):
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            for delta, finish in (({"role": "assistant", "content": reply}, None), ({}, "stop")):
                chunk = dict(base, object="chat.completion.chunk", choices=[{"index": 0, "delta": delta, "finish_reason": finish}])
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            return
        body = json.dumps(dict(base, object="chat.completion",
                               choices=[{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                               usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2})).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8089
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()

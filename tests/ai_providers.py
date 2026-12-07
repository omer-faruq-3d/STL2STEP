"""AI providers against a local mock server: OpenAI-compatible, Gemini (native), Claude (Anthropic SDK).

    python tests/ai_providers.py

No real service is contacted and no real key is used. The Claude part is skipped if the `anthropic` package
is not installed."""
import sys, os, json, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from stl2step import ai

ANSWER = json.dumps({"kararlar": [{"id": 1, "kabul": True, "neden": "noise"}, {"id": 2, "kabul": False, "neden": "draft"}]})
seen = []


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        hdr = {k.lower(): v for k, v in self.headers.items()}
        wants_json = "kararlar" in json.dumps(body)
        text = ANSWER if wants_json else "ok"
        if self.path.endswith("/chat/completions"):
            seen.append(("openai", hdr.get("authorization"), body.get("model"), [m["role"] for m in body["messages"]]))
            out = {"choices": [{"message": {"role": "assistant", "content": text}}], "usage": {"prompt_tokens": 11, "completion_tokens": 7}}
        elif ":generateContent" in self.path:
            seen.append(("gemini", hdr.get("x-goog-api-key"), self.path, "systemInstruction" in body))
            out = {"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": "STOP"}],
                   "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 8}}
        elif self.path.endswith("/v1/messages"):
            seen.append(("anthropic", hdr.get("x-api-key"), body.get("model"), "system" in body, hdr.get("anthropic-version") is not None))
            out = {"id": "msg_test", "type": "message", "role": "assistant", "model": body.get("model"),
                   "content": [{"type": "text", "text": text}], "stop_reason": "end_turn", "stop_sequence": None,
                   "usage": {"input_tokens": 13, "output_tokens": 9}}
        else:
            self.send_response(404); self.end_headers(); return
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


srv = HTTPServer(("127.0.0.1", 0), H)
port = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()
base = "http://127.0.0.1:%d" % port
KEY = "test-key-not-real"
cfgs = {
    "openai": dict(saglayici="Ozel (OpenAI uyumlu)", tur="openai", base_url=base + "/v1", model="m-openai", api_key=KEY),
    "gemini": dict(saglayici="Google Gemini", tur="gemini", base_url=base + "/v1beta", model="m-gemini", api_key=KEY),
    "anthropic": dict(saglayici="Claude (Anthropic)", tur="anthropic", base_url=base, model="m-claude", api_key=KEY),
}
try:
    import anthropic  # noqa: F401
except ImportError:
    print("anthropic package not installed: Claude part skipped")
    del cfgs["anthropic"]
questions = [dict(id=1, kural="yon"), dict(id=2, kural="yaricap")]
fail = 0
for name, cfg in cfgs.items():
    ok, msg = ai.test(cfg)
    logs = []
    got = ai.decide(questions, dict(boyut_mm=[10, 20, 30]), cfg, logs.append)
    good = ok and got == {1: True, 2: False} and any("giris" in l for l in logs)
    fail += not good
    print("%-10s test %s | decide %s | %s | %s" % (name, ok, got, "OK" if good else "FAIL", msg))
    for l in logs[-1:]:
        print("           ", l.strip())
for s in seen:
    print("  server saw:", s)
# settings logic
checks = [
    ("legacy config without kind -> preset kind", ai.kind_of(dict(saglayici="Google Gemini")) == "gemini"),
    ("unknown legacy name -> openai", ai.kind_of(dict(saglayici="whatever")) == "openai"),
    ("claude needs no key", ai.configured(dict(tur="anthropic", model="x", base_url="", api_key=""))),
    ("openai needs key", not ai.configured(dict(tur="openai", model="x", base_url="https://api.example.com/v1", api_key=""))),
    ("local openai needs no key", ai.configured(dict(tur="openai", model="x", base_url="http://localhost:11434/v1", api_key=""))),
    ("gemini needs key", not ai.configured(dict(tur="gemini", model="x", base_url="https://g.example/v1beta", api_key=""))),
    ("no model -> not configured", not ai.configured(dict(tur="anthropic", model="", api_key="k"))),
]
for name, okc in checks:
    fail += not okc
    print("  %-44s %s" % (name, "OK" if okc else "FAIL"))
# missing SDK gives a clear message and no crash
sys.modules["anthropic"] = None
ok, msg = ai.test(dict(saglayici="Claude (Anthropic)", tur="anthropic", base_url=base, model="m-claude", api_key=KEY))
good = (not ok) and "pip install anthropic" in msg
fail += not good
print("  %-44s %s | %s" % ("missing anthropic package", "OK" if good else "FAIL", msg[:90]))
got = ai.decide(questions, {}, dict(tur="anthropic", base_url=base, model="m-claude", api_key=KEY), lambda s: None)
fail += got != {}
print("  %-44s %s" % ("decide falls back to defaults", "OK" if got == {} else "FAIL"))
print("FAILED %d" % fail if fail else "all ok")
sys.exit(1 if fail else 0)

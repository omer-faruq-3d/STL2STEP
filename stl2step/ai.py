"""Optional AI advice for the few idealisation decisions the rules cannot settle on their own.

Nothing here is needed for a conversion; without a key the tool simply keeps its own cautious defaults.
Three kinds of service are supported:

  "openai"     any service that speaks the OpenAI "chat completions" format (most of them do)
  "anthropic"  Claude, through Anthropic's own SDK (see ai_claude.py; needs `pip install anthropic`)
  "gemini"     Google Gemini, through its own generateContent REST interface

What is sent: a short text table of the borderline changes (kind, size, how far faces would move) and the
part's overall size. No geometry, no file names, no mesh.
"""
import json
import os
import urllib.error
import urllib.request

# name -> (kind, base URL, suggested model). Model names change over time: URL and model are editable in the
# settings window.
PRESETS = {
    "DeepSeek": ("openai", "https://api.deepseek.com/v1", "deepseek-chat"),
    "OpenAI": ("openai", "https://api.openai.com/v1", "gpt-4o-mini"),
    "Claude (Anthropic)": ("anthropic", "", "claude-haiku-5-5"),
    "Google Gemini": ("gemini", "https://generativelanguage.googleapis.com/v1beta", "gemini-flash-latest"),
    "Mistral": ("openai", "https://api.mistral.ai/v1", "mistral-small-latest"),
    "OpenRouter": ("openai", "https://openrouter.ai/api/v1", "deepseek/deepseek-chat"),
    "Ollama (yerel, anahtarsiz)": ("openai", "http://localhost:11434/v1", ""),
    "Ozel (OpenAI uyumlu)": ("openai", "", ""),
}

SYSTEM = (
    "You help a CAD clean-up tool. A triangle mesh was converted to analytic surfaces; the tool now wants to "
    "snap almost-exact relations to exact ones (make nearly parallel faces parallel, nearly equal radii equal, "
    "nearly coplanar faces coplanar, nearly coaxial holes coaxial). For each proposed change decide whether a "
    "mechanical designer most likely INTENDED the exact relation (accept) or whether the small difference is "
    "probably deliberate (reject). Accept when the difference is tiny compared with the part and looks like "
    "export or assembly noise; reject when it is a meaningful fraction of the feature size, e.g. a draft angle, "
    "a press-fit versus clearance radius, or a real step. Answer with JSON only, exactly: "
    '{"kararlar": [{"id": <number>, "kabul": true|false, "neden": "<short reason>"}]}'
)


def config_path():
    base = os.environ.get("APPDATA") or os.path.expanduser("~")
    return os.path.join(base, "STL2STEP", "ai.json")


def kind_of(cfg):
    """Which interface the configured service speaks. Settings saved before the kinds existed have none:
    they are taken from the preset of that name, or as OpenAI-compatible."""
    k = cfg.get("tur")
    if k in ("openai", "anthropic", "gemini"):
        return k
    return PRESETS.get(cfg.get("saglayici", ""), ("openai",))[0]


def load_config():
    kind, url, model = PRESETS["DeepSeek"]
    cfg = {"saglayici": "DeepSeek", "tur": kind, "base_url": url, "model": model, "api_key": ""}
    try:
        with open(config_path(), "r", encoding="utf-8") as fh:
            saved = json.load(fh)
        cfg.update(saved)
        if "tur" not in saved:
            cfg["tur"] = kind_of(saved)
    except (OSError, ValueError):
        pass
    env = os.environ.get("STL2STEP_AI_KEY")
    if env:
        cfg["api_key"] = env
    return cfg


def save_config(cfg):
    path = config_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, ensure_ascii=False, indent=2)
    return path


def _local(url):
    host = url.split("//", 1)[-1].split("/", 1)[0].rsplit(":", 1)[0].strip("[]").lower()
    return host in ("localhost", "127.0.0.1", "::1")


def configured(cfg=None):
    cfg = cfg or load_config()
    if not cfg.get("model"):
        return False
    kind = kind_of(cfg)
    if kind == "anthropic":
        return True                 # without a key the SDK looks for ANTHROPIC_API_KEY or an `ant auth login`
    if not cfg.get("base_url"):
        return False
    return bool(cfg.get("api_key")) or (kind == "openai" and _local(cfg["base_url"]))


def _post(url, body, headers, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST",
                                 headers=dict({"Content-Type": "application/json"}, **headers))
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _ask_openai(cfg, system, user, timeout):
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    headers = {"Authorization": "Bearer " + cfg["api_key"]} if cfg.get("api_key") else {}
    data = _post(cfg["base_url"].rstrip("/") + "/chat/completions",
                 {"model": cfg["model"], "temperature": 0, "messages": messages}, headers, timeout)
    usage = data.get("usage") or {}
    return data["choices"][0]["message"]["content"], (usage.get("prompt_tokens"), usage.get("completion_tokens"))


def _ask_gemini(cfg, system, user, timeout):
    body = {"contents": [{"role": "user", "parts": [{"text": user}]}], "generationConfig": {"temperature": 0}}
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    model = cfg["model"].split("/", 1)[-1]                     # accept "models/<name>" as well
    data = _post("%s/models/%s:generateContent" % (cfg["base_url"].rstrip("/"), model), body,
                 {"x-goog-api-key": cfg["api_key"]}, timeout)
    cand = (data.get("candidates") or [{}])[0]
    text = "".join(p.get("text", "") for p in (cand.get("content") or {}).get("parts", []))
    if not text:
        raise RuntimeError("bos yanit (%s)" % (cand.get("finishReason") or data.get("promptFeedback") or "neden bilinmiyor"))
    usage = data.get("usageMetadata") or {}
    return text, (usage.get("promptTokenCount"), usage.get("candidatesTokenCount"))


def ask(cfg, system, user, timeout=60):
    """One question, one answer. Returns (text, (input tokens, output tokens))."""
    kind = kind_of(cfg)
    if kind == "anthropic":
        from . import ai_claude
        return ai_claude.ask(cfg, system, user, timeout)
    if kind == "gemini":
        return _ask_gemini(cfg, system, user, timeout)
    return _ask_openai(cfg, system, user, timeout)


def test(cfg):
    """Tiny request to check the settings. Returns (ok, message)."""
    try:
        text, _ = ask(cfg, "", "Reply with the single word: ok", timeout=30)
        return True, "Baglanti calisiyor. Yanit: %s" % text.strip()[:60]
    except urllib.error.HTTPError as e:
        return False, "Sunucu hatasi %s: %s" % (e.code, e.read().decode("utf-8", "replace")[:200])
    except Exception as e:  # network, JSON shape, missing package, ...
        return False, "Baglanamadi: %s" % e


def decide(questions, context, cfg=None, log=None):
    """questions: list of dicts with an integer "id". Returns {id: bool} for the answers the model gave;
    an empty dict (so the caller keeps its own defaults) if anything goes wrong."""
    log = log or (lambda *a: None)
    cfg = cfg or load_config()
    if not questions or not configured(cfg):
        return {}
    payload = {"parca": context, "oneriler": questions}
    try:
        text, usage = ask(cfg, SYSTEM, json.dumps(payload, ensure_ascii=False))
        a, b = text.find("{"), text.rfind("}")
        data = json.loads(text[a:b + 1])
        out = {}
        for item in data.get("kararlar", []):
            out[int(item["id"])] = bool(item["kabul"])
            log("    AI [%s] %s: %s" % (item["id"], "kabul" if item["kabul"] else "ret", str(item.get("neden", ""))[:120]))
        if usage and usage[0] is not None:
            log("    AI kullanimi: %s giris + %s cikis token" % (usage[0], usage[1] if usage[1] is not None else "?"))
        return out
    except Exception as e:
        log("  AI'a sorulamadi (%s); kendi varsayilan kararlar kullanildi" % e)
        return {}

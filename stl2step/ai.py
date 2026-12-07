"""Optional AI advice for the few idealisation decisions the rules cannot settle on their own.

Provider-neutral: any service that speaks the OpenAI "chat completions" format works. Nothing here is needed
for a conversion; without a key the tool simply keeps its own cautious defaults.

What is sent: a short text table of the borderline changes (kind, size, how far faces would move) and the
part's overall size. No geometry, no file names, no mesh.
"""
import json
import os
import urllib.error
import urllib.request

# (base URL, suggested model). Model names change over time: both fields are editable in the settings window.
PRESETS = {
    "DeepSeek": ("https://api.deepseek.com/v1", "deepseek-chat"),
    "OpenAI": ("https://api.openai.com/v1", "gpt-4o-mini"),
    "OpenRouter": ("https://openrouter.ai/api/v1", "deepseek/deepseek-chat"),
    "Ozel (OpenAI uyumlu)": ("", ""),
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


def load_config():
    cfg = {"saglayici": "DeepSeek", "base_url": PRESETS["DeepSeek"][0], "model": PRESETS["DeepSeek"][1], "api_key": ""}
    try:
        with open(config_path(), "r", encoding="utf-8") as fh:
            cfg.update(json.load(fh))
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


def configured(cfg=None):
    cfg = cfg or load_config()
    return bool(cfg.get("base_url") and cfg.get("model") and cfg.get("api_key"))


def _chat(cfg, messages, timeout=60):
    url = cfg["base_url"].rstrip("/") + "/chat/completions"
    body = json.dumps({"model": cfg["model"], "temperature": 0, "messages": messages}).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST", headers={
        "Content-Type": "application/json", "Authorization": "Bearer " + cfg["api_key"]})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    usage = data.get("usage") or {}
    return data["choices"][0]["message"]["content"], usage


def test(cfg):
    """Tiny request to check the settings. Returns (ok, message)."""
    try:
        text, _ = _chat(cfg, [{"role": "user", "content": "Reply with the single word: ok"}], timeout=30)
        return True, "Baglanti calisiyor. Yanit: %s" % text.strip()[:60]
    except urllib.error.HTTPError as e:
        return False, "Sunucu hatasi %s: %s" % (e.code, e.read().decode("utf-8", "replace")[:200])
    except Exception as e:  # network, JSON shape, ...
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
        text, usage = _chat(cfg, [{"role": "system", "content": SYSTEM},
                                  {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}])
        a, b = text.find("{"), text.rfind("}")
        data = json.loads(text[a:b + 1])
        out = {}
        for item in data.get("kararlar", []):
            out[int(item["id"])] = bool(item["kabul"])
            log("    AI [%s] %s: %s" % (item["id"], "kabul" if item["kabul"] else "ret", str(item.get("neden", ""))[:120]))
        if usage:
            log("    AI kullanimi: %s giris + %s cikis token" % (usage.get("prompt_tokens", "?"), usage.get("completion_tokens", "?")))
        return out
    except Exception as e:
        log("  AI'a sorulamadi (%s); kendi varsayilan kararlar kullanildi" % e)
        return {}

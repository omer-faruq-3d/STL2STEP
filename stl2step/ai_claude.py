"""Claude as the optional adviser, through Anthropic's own Python SDK.

Kept apart from ai.py so that the SDK is needed only by those who choose Claude:

    .venv\\Scripts\\python.exe -m pip install anthropic

Credentials: the key from the settings window if one was entered; otherwise the SDK's own lookup
(ANTHROPIC_API_KEY, or a profile created with `ant auth login`).
"""


def ask(cfg, system, user, timeout=60):
    """One question, one answer. Returns (text, (input tokens, output tokens))."""
    try:
        import anthropic
    except ImportError:
        raise RuntimeError("Claude icin 'anthropic' paketi gerekli: .venv\\Scripts\\python.exe -m pip install anthropic")
    options = {"timeout": float(timeout)}
    if cfg.get("api_key"):
        options["api_key"] = cfg["api_key"]
    if cfg.get("base_url"):                       # empty = Anthropic's own address
        options["base_url"] = cfg["base_url"]
    client = anthropic.Anthropic(**options)
    request = {"model": cfg["model"], "max_tokens": 4000, "messages": [{"role": "user", "content": user}]}
    if system:
        request["system"] = system
    response = client.messages.create(**request)
    if response.stop_reason in ("max_tokens", "refusal"):
        raise RuntimeError("yanit tamamlanmadi (%s)" % response.stop_reason)
    text = "".join(block.text for block in response.content if block.type == "text")
    if not text:
        raise RuntimeError("bos yanit")
    return text, (response.usage.input_tokens, response.usage.output_tokens)

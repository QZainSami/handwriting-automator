"""
Lightweight, zero-dependency optional AI API helper (pure Python stdlib urllib).
Supports Google Gemini, OpenAI / OpenAI-compatible APIs, and local Ollama/LM Studio endpoints.
"""

import base64
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional, Tuple


DEFAULT_MODELS = {
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-mini",
    "ollama": "llama3.2",
}


def _http_post_json(url: str, payload: dict, headers: Optional[dict] = None, timeout: int = 45) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", "User-Agent": "HandwritingAutomator/1.0"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {body[:280]}") from exc
    except Exception as exc:
        raise RuntimeError(str(exc)) from exc


def call_text_or_vision(
    provider: str,
    api_key: str,
    model: str,
    prompt: str,
    base_url: str = "",
    image_path: Optional[Path] = None,
) -> str:
    """Invoke configured Vision/LLM endpoint and return plain text output."""
    prov = (provider or "disabled").strip().lower()
    if prov == "disabled":
        raise RuntimeError("API integration is disabled. Configure an API provider in Settings first.")

    model = (model or DEFAULT_MODELS.get(prov, "gpt-4o-mini")).strip()

    if prov == "gemini":
        if not api_key.strip():
            raise RuntimeError("Gemini API key is required.")
        parts = [{"text": prompt}]
        if image_path and Path(image_path).exists():
            raw_b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
            ext = Path(image_path).suffix.lower()
            mime = "image/png" if ext == ".png" else "image/jpeg"
            parts.append({"inlineData": {"mimeType": mime, "data": raw_b64}})

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        resp = _http_post_json(
            url,
            {"contents": [{"parts": parts}]},
            headers={"x-goog-api-key": api_key.strip()},
        )
        cands = resp.get("candidates", [])
        if not cands:
            raise RuntimeError(f"Empty response from Gemini: {resp}")
        out_parts = cands[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in out_parts).strip()

    # OpenAI / OpenAI-compatible / Ollama /v1
    if prov == "ollama":
        root_url = (base_url.strip() or "http://127.0.0.1:11434/v1").rstrip("/")
    else:
        root_url = (base_url.strip() or "https://api.openai.com/v1").rstrip("/")
    if not root_url.endswith("/chat/completions"):
        url = f"{root_url}/chat/completions"
    else:
        url = root_url

    headers = {}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    if image_path and Path(image_path).exists():
        raw_b64 = base64.b64encode(Path(image_path).read_bytes()).decode("ascii")
        ext = Path(image_path).suffix.lower()
        mime = "image/png" if ext == ".png" else "image/jpeg"
        content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{raw_b64}"}},
        ]
    else:
        content = prompt

    resp = _http_post_json(
        url,
        {"model": model, "messages": [{"role": "user", "content": content}], "temperature": 0.3},
        headers=headers,
    )
    choices = resp.get("choices", [])
    if not choices:
        raise RuntimeError(f"Unexpected response from endpoint: {resp}")
    return str(choices[0].get("message", {}).get("content", "")).strip()


def test_api_connection(provider: str, api_key: str, model: str, base_url: str = "") -> Tuple[bool, str]:
    try:
        reply = call_text_or_vision(provider, api_key, model, "Reply strictly with OK.", base_url=base_url)
        return True, f"Connected successfully ({reply[:40]})"
    except Exception as exc:
        return False, str(exc)


def format_text_for_notebook(provider: str, api_key: str, model: str, raw_text: str, base_url: str = "") -> str:
    """Clean messy text/PDF dumps into notebook-ready headings, bullets, graphs & Markdown tables."""
    prompt = (
        "Reformat the document text below so it is super clean, readable, and ready to write out on ruled notebook paper.\n"
        "Rules:\n"
        "- Preserve all factual content faithfully; do not invent information.\n"
        "- Use clean numbered headings (e.g. '1. Topic Name'), concise paragraphs, and '-' bullets.\n"
        "- Convert tabular comparisons into Markdown pipe tables (| Col1 | Col2 |).\n"
        "- If the text describes a graph or tree structure clearly, you may include [GRAPH: A -> B (4), ...] or [TREE: [root, left, right]].\n"
        "- Output ONLY the formatted plain text/Markdown (no enclosing code fences).\n\n"
        f"DOCUMENT:\n{raw_text[:12000]}"
    )
    return call_text_or_vision(provider, api_key, model, prompt, base_url=base_url)


def image_to_diagram_spec(provider: str, api_key: str, model: str, image_path: Path, base_url: str = "") -> str:
    """Parse a photographed whiteboard/slide graph or table into notebook-renderable tag/Markdown."""
    prompt = (
        "Inspect this image and extract the main graph, tree, table, or study notes.\n"
        "- If it is a table: return a clean Markdown pipe table (| Col 1 | Col 2 |).\n"
        "- If it is a graph: return strictly [GRAPH: A -> B (w), ...] for directed or [GRAPH: A -- B, ...] for undirected.\n"
        "- If it is a binary tree: return strictly [TREE: [val, left, right]] using Python nested lists and None.\n"
        "- Return ONLY the extracted formatted block with zero extra commentary."
    )
    return call_text_or_vision(provider, api_key, model, prompt, base_url=base_url, image_path=image_path)

#!/usr/bin/env python3
"""
OpenCode Responses Bridge — local adapter: OpenAI Chat Completions <-> Responses API.

Why it exists:
  Many agent clients' custom-model channels only speak OpenAI *Chat Completions*.
  Some upstreams (e.g. OpenCode Go, model gpt-5.6-luna) only expose the OpenAI
  *Responses API*. This bridge accepts Chat Completions requests on
  http://127.0.0.1:8787/v1/chat/completions, translates them to the Responses
  API, forwards to the upstream, and translates the reply back to Chat
  Completions (streaming SSE supported). Works with ANY Responses API endpoint
  (set OPENCODE_UPSTREAM).

Features:
  - Text + streaming (SSE)
  - Tool calls: single- and multi-round, multiple concurrent calls
    (function_call <-> tool_calls), tool_choice mapping
  - Reasoning passthrough: upstream reasoning text -> reasoning_content
  - Multimodal input: user image_url parts -> input_image parts
  - Upstream URL / host / port configurable via environment variables
  - API key relayed from the incoming Authorization header, so the key lives
    in exactly one place (the client's model config)
  - Privacy-safe logging: by default only a one-line summary is logged and
    nothing is written next to the script; set BRIDGE_DEBUG=1 to record
    headers (auth redacted) / request body and write debug dumps, all under
    the system temp directory (never inside the skill folder).

Usage:
  python proxy.py                              # defaults 127.0.0.1:8787
  PROXY_PORT=9000 python proxy.py              # custom port
  OPENCODE_UPSTREAM=https://... python proxy.py  # custom upstream
  BRIDGE_DEBUG=1 python proxy.py               # full request logging + dumps

Smoke test:
  curl http://127.0.0.1:8787/v1/chat/completions \
    -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
    -d '{"model":"gpt-5.6-luna","messages":[{"role":"user","content":"hi"}],"stream":false}'
"""

import json
import os
import stat
import tempfile
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

UPSTREAM = os.environ.get("OPENCODE_UPSTREAM", "https://opencode.ai/zen/go/v1/responses")
LISTEN_HOST = os.environ.get("PROXY_HOST", "127.0.0.1")
LISTEN_PORT = int(os.environ.get("PROXY_PORT", "8787"))
MAX_BODY_BYTES = int(os.environ.get("BRIDGE_MAX_BODY_BYTES", 64 * 1024 * 1024))

# When set to 1/true/yes/on, the proxy records headers (Authorization redacted)
# and the request body (first 8000 chars) to the log, and writes debug dump
# files. All log/dump files live under the system temp directory so no runtime
# artifacts are ever created inside the skill folder.
DEBUG = os.environ.get("BRIDGE_DEBUG", "").strip().lower() in ("1", "true", "yes", "on")

# Cloudflare rejects Python-urllib's default UA (error 1010); spoof a browser UA.
BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

LOG_DIR = os.path.join(tempfile.gettempdir(), "opencode-responses-bridge")
LOG_PATH = os.path.join(LOG_DIR, "proxy-requests.log")
FULL_UP_PATH = os.path.join(LOG_DIR, "proxy-last-upstream.json")
FULL_ERR_PATH = os.path.join(LOG_DIR, "proxy-last-error.txt")


def _open_log(path, mode):
    # Reject linked log paths and, on POSIX, shared writable directories.
    os.makedirs(LOG_DIR, mode=0o700, exist_ok=True)
    info = os.lstat(LOG_DIR)
    if not stat.S_ISDIR(info.st_mode) or (
        os.name == "posix" and (info.st_uid != os.getuid() or info.st_mode & 0o022)
    ):
        raise OSError("Unsafe log directory")

    def opener(name, flags):
        if os.path.islink(name):
            raise OSError("Unsafe log file")
        fd = os.open(name, flags | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            if os.name == "posix":
                os.fchmod(fd, 0o600)
        except OSError:
            os.close(fd)
            raise
        return fd

    return open(path, mode, encoding="utf-8", opener=opener)


def _log(msg):
    """Append a line to proxy-requests.log (best-effort, never raises)."""
    try:
        with _open_log(LOG_PATH, "a") as f:
            f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")
    except Exception:
        pass


def _dump(path, text):
    """Overwrite a debug dump file (best-effort, never raises)."""
    try:
        with _open_log(path, "w") as f:
            f.write(text)
    except Exception:
        pass


# --------------------------------------------------------------------------
# Chat Completions -> Responses API
# --------------------------------------------------------------------------
def _convert_tool(tool):
    """OpenAI chat 'function' tool -> Responses API function tool."""
    if tool.get("type") == "function":
        fn = tool.get("function", {})
        return {
            "type": "function",
            "name": fn.get("name"),
            "description": fn.get("description", ""),
            "parameters": fn.get("parameters", {}),
            **({"strict": fn["strict"]} if "strict" in fn else {}),
        }
    return tool


def _convert_tool_choice(tc):
    if tc is None:
        return None
    if isinstance(tc, str):
        return tc  # "auto" / "required" / "none"
    if tc.get("type") == "function":
        return {"type": "function", "name": tc.get("function", {}).get("name")}
    return tc


def _content_to_parts(content, target_type="input_text"):
    """Convert Chat Completions content (str or parts list) into Responses API parts.

    Chat Completions uses part types 'text'/'image_url'; the Responses API uses
    'input_text'/'output_text'/'input_image'. Passing 'text' parts through raw
    makes the upstream return invalid_prompt, so every part is re-typed here.
    target_type is the text part type to emit ('input_text' for user, 'output_text'
    for assistant). Images are always emitted as 'input_image' (assistant history
    normally has no images).
    """
    if isinstance(content, str):
        return [{"type": target_type, "text": content}]
    parts = []
    if isinstance(content, list):
        for p in content:
            if isinstance(p, str):
                parts.append({"type": target_type, "text": p})
                continue
            if not isinstance(p, dict):
                continue
            t = p.get("type")
            if t in ("text", "input_text", "output_text"):
                txt = p.get("text")
                if txt:
                    parts.append({"type": target_type, "text": txt})
            elif t == "image_url":
                url = p.get("image_url")
                detail = url.get("detail") if isinstance(url, dict) else None
                if isinstance(url, dict):
                    url = url.get("url")
                if url:
                    parts.append({"type": "input_image", "image_url": url})
                    if detail:
                        parts[-1]["detail"] = detail
    return parts or None


def _messages_to_input(messages):
    """Convert a Chat Completions message list into a Responses API input list."""
    items = []
    for m in messages:
        role = m.get("role")
        content = m.get("content")

        if role == "system":
            # system messages are folded into top-level 'instructions' at call site
            continue

        if role in ("user", "developer"):
            conv = _content_to_parts(content, target_type="input_text")
            if conv:
                items.append({"role": role, "content": conv})
            continue

        if role == "assistant":
            for tc in m.get("tool_calls", []) or []:
                fn = tc.get("function", {})
                items.append(
                    {
                        "type": "function_call",
                        "call_id": tc.get("id"),
                        "name": fn.get("name"),
                        "arguments": fn.get("arguments", ""),
                    }
                )
            if content:
                conv = _content_to_parts(content, target_type="output_text")
                if conv:
                    items.append({"role": "assistant", "content": conv})
            continue

        if role == "tool":
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": m.get("tool_call_id"),
                    "output": content if isinstance(content, str) else json.dumps(content),
                }
            )
            continue

    return items


def build_responses_payload(req):
    messages = req.get("messages", [])
    system_texts = []
    for m in messages:
        if m.get("role") == "system" and m.get("content"):
            c = m["content"]
            if isinstance(c, str):
                system_texts.append(c)
            elif isinstance(c, list):
                for p in c:
                    if isinstance(p, str):
                        system_texts.append(p)
                    elif isinstance(p, dict) and p.get("text"):
                        system_texts.append(p["text"])
    payload = {
        "model": req.get("model", "gpt-5.6-luna"),
        "input": _messages_to_input(messages),
        "stream": bool(req.get("stream", False)),
    }
    if system_texts:
        payload["instructions"] = "\n\n".join(system_texts)
    if "max_tokens" in req:
        payload["max_output_tokens"] = req["max_tokens"]
    elif "max_completion_tokens" in req:
        payload["max_output_tokens"] = req["max_completion_tokens"]
    if req.get("tools"):
        payload["tools"] = [_convert_tool(t) for t in req["tools"]]
    if req.get("tool_choice"):
        payload["tool_choice"] = _convert_tool_choice(req["tool_choice"])
    for k in ("temperature", "top_p", "parallel_tool_calls"):
        if k in req:
            payload[k] = req[k]
    return payload


# --------------------------------------------------------------------------
# Responses API -> Chat Completions
# --------------------------------------------------------------------------
def _extract_text_tools_reasoning(resp):
    text_parts, tool_calls, reasoning_parts = [], [], []
    for item in resp.get("output", []) or []:
        t = item.get("type")
        if t == "message":
            for c in item.get("content", []) or []:
                if c.get("type") == "output_text":
                    text_parts.append(c.get("text", ""))
        elif t == "function_call":
            tool_calls.append(
                {
                    "id": item.get("call_id") or item.get("id"),
                    "type": "function",
                    "function": {
                        "name": item.get("name"),
                        "arguments": item.get("arguments", ""),
                    },
                }
            )
        elif t == "reasoning":
            for s in item.get("summary", []) or []:
                reasoning_parts.append(s.get("text", ""))
    return "".join(text_parts), tool_calls, "".join(reasoning_parts)


def _finish_reason(resp, has_calls):
    status = resp.get("status")
    if resp.get("error") or status not in (None, "completed", "incomplete"):
        raise ValueError("Unsuccessful upstream response")
    if status == "incomplete":
        reason = (resp.get("incomplete_details") or {}).get("reason")
        if reason == "max_output_tokens":
            return "length"
        if reason == "content_filter":
            return "content_filter"
        raise ValueError("Incomplete upstream response")
    return "tool_calls" if has_calls else "stop"


def build_chat_response(resp, model):
    if not isinstance(resp, dict) or not isinstance(resp.get("output"), list):
        raise ValueError("Invalid upstream response")
    text, tool_calls, reasoning = _extract_text_tools_reasoning(resp)
    finish = _finish_reason(resp, tool_calls)
    message = {"role": "assistant", "content": text if text else None}
    if reasoning:
        message["reasoning_content"] = reasoning
    if finish == "tool_calls":
        message["tool_calls"] = tool_calls
    usage = resp.get("usage", {}) or {}
    return {
        "id": "chatcmpl-" + str(resp.get("id", "local")),
        "object": "chat.completion",
        "created": int(resp.get("created_at") or time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish,
            }
        ],
        "usage": {
            "prompt_tokens": usage.get("input_tokens", 0),
            "completion_tokens": usage.get("output_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
        },
    }


# --------------------------------------------------------------------------
# Streaming
# --------------------------------------------------------------------------
def _sse(obj):
    return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"


def _chunk(model, delta, finish=None):
    return {
        "id": "chatcmpl-local",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def _stream_from_responses(upstream_body, model, wfile):
    """Read Responses API SSE and write Chat Completions SSE to wfile."""

    def send(delta, finish=None):
        wfile.write(_sse(_chunk(model, delta, finish)).encode("utf-8"))
        wfile.flush()

    send({"role": "assistant"})
    calls = {}  # item_id -> Chat function call, in first-seen order
    streamed = set()
    final = {}

    for raw in upstream_body:
        line = raw.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        evt = json.loads(data)
        etype = evt.get("type")
        if etype in ("error", "response.failed", "response.cancelled") or evt.get("error"):
            raise ValueError("Upstream stream failed")
        if etype in ("response.completed", "response.incomplete"):
            final = evt.get("response", {})
            final.setdefault("status", etype.split(".")[1])
            break

        if etype in ("response.output_text.delta", "response.reasoning_summary_text.delta"):
            key = "content" if etype == "response.output_text.delta" else "reasoning_content"
            if evt.get("delta"):
                streamed.add(key)
                send({key: evt["delta"]})
        elif etype in ("response.output_item.added", "response.output_item.done"):
            item = evt.get("item", {})
            if item.get("type") == "function_call":
                iid = item.get("id") or evt.get("output_index")
                call = calls.setdefault(iid, {"id": item.get("call_id") or iid})
                if item.get("call_id"):
                    call["id"] = item["call_id"]
                if item.get("name"):
                    call["name"] = item["name"]
                if item.get("arguments"):
                    call["arguments"] = item["arguments"]
        elif etype in (
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
        ):
            iid = evt.get("item_id") or evt.get("output_index")
            if iid in calls:
                if etype.endswith(".done"):
                    calls[iid]["arguments"] = evt["arguments"]
                else:
                    calls[iid]["arguments"] = calls[iid].get("arguments", "") + evt["delta"]
    else:
        raise ValueError("Upstream stream ended without a terminal event")

    # A completed response may carry the only copy of the output. Prefer
    # its complete function calls, but never replay already streamed text.
    text, tools, reasoning = _extract_text_tools_reasoning(final)
    finish = _finish_reason(final, tools or calls)
    if text and "content" not in streamed:
        send({"content": text})
    if reasoning and "reasoning_content" not in streamed:
        send({"reasoning_content": reasoning})
    if finish == "tool_calls":
        if not tools:
            tools = [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {"name": call["name"], "arguments": call.get("arguments", "")},
                }
                for call in calls.values()
            ]
        send({"tool_calls": [dict(tool, index=i) for i, tool in enumerate(tools)]})
    send({}, finish)
    wfile.write(b"data: [DONE]\n\n")
    wfile.flush()


# --------------------------------------------------------------------------
# HTTP handler
# --------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 180

    def log_message(self, *args):
        pass  # quiet

    def do_GET(self):
        if self.path.rstrip("/") == "/health":
            self._json(200, b'{"status":"ok"}')
        else:
            self.send_error(404)

    def _json(self, status, body):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self._headers_sent = True
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _reject(self, status, message):
        # A rejected request may have unread bytes on the connection.
        self.close_connection = True
        self.send_error(status, message)

    def do_POST(self):
        if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
            self._reject(404, "not found")
            return

        started = time.time()
        lengths = self.headers.get_all("Content-Length", [])
        if self.headers.get("Transfer-Encoding") is not None or len(lengths) > 1:
            self._reject(400, "unsupported request framing")
            return
        if not lengths:
            self._reject(411, "Content-Length required")
            return
        length = lengths[0].strip()
        if not length.isascii() or not length.isdecimal():
            self._reject(400, "invalid Content-Length")
            return
        length = length.lstrip("0") or "0"
        if len(length) > len(str(MAX_BODY_BYTES)) or int(length) > MAX_BODY_BYTES:
            self._reject(413, "request too large")
            return

        try:
            body = self.rfile.read(int(length))
            if len(body) != int(length):
                raise ValueError("short request")
            req = json.loads(body.decode("utf-8"))
            if not isinstance(req, dict) or not isinstance(req.get("messages"), list):
                raise ValueError("expected a messages array")
            model = req.get("model", "gpt-5.6-luna")
            if not isinstance(model, str) or not isinstance(req.get("stream", False), bool):
                raise ValueError("invalid model or stream")
            payload = build_responses_payload(req)
            data = json.dumps(payload).encode("utf-8")
        except (ValueError, TypeError, AttributeError, RecursionError):
            self._reject(400, "invalid chat request")
            return

        auth = self.headers.get("Authorization", "").strip()
        parts = auth.split(None, 1)
        token = parts[1] if len(parts) == 2 and parts[0].lower() == "bearer" else auth
        if "\r" in token or "\n" in token or len(self.headers.get_all("Authorization", [])) > 1:
            self._reject(400, "invalid authorization")
            return

        def redact(text):
            return text.replace(token, "***") if token else text

        _log(f">>> {self.command} {self.path} model={redact(json.dumps(model))}")
        if DEBUG:
            headers = {
                k: v if k.lower() in ("content-length", "content-type", "accept") else "***"
                for k, v in self.headers.items()
            }
            _log("headers: " + redact(json.dumps(headers)))
            _log("body(first 8000): " + redact(body.decode("utf-8"))[:8000])
            _dump(FULL_UP_PATH, redact(data.decode("utf-8")))

        self._headers_sent = False
        try:
            upstream_req = urllib.request.Request(UPSTREAM, data=data, method="POST")
            upstream_req.add_header("Content-Type", "application/json")
            upstream_req.add_header("User-Agent", BROWSER_UA)
            upstream_req.add_header("Accept", "application/json, text/event-stream")
            if token:
                upstream_req.add_unredirected_header("Authorization", "Bearer " + token)

            try:
                upstream = urllib.request.urlopen(upstream_req, timeout=180)
            except urllib.error.HTTPError as exc:
                upstream = exc
            with upstream as resp:
                status = resp.getcode()
                ctype = resp.headers.get("Content-Type", "").lower()
                if status != 200:
                    err = resp.read()
                    if DEBUG:
                        _dump(FULL_ERR_PATH, redact(err.decode("utf-8", "replace")))
                    _log(f"<<< upstream HTTP {status}")
                    self._json(status, err)
                    return

                is_sse = "text/event-stream" in ctype
                if is_sse or (payload["stream"] and "application/json" not in ctype):
                    events = resp
                else:
                    result = json.loads(resp.read().decode("utf-8"))
                    if not payload["stream"]:
                        out = build_chat_response(result, model)
                        self._json(200, out)
                        _log(f"<<< 200 json ({int((time.time() - started) * 1000)}ms)")
                        return
                    # Some upstreams ignore stream=true and send a single JSON response.
                    build_chat_response(result, model)  # validate before sending headers
                    events = [_sse({"type": "response.completed", "response": result}).encode()]

                # Without a Content-Length or chunked encoding, EOF frames the
                # response. [DONE] alone does not end an HTTP/1.1 body.
                self.close_connection = True
                self._headers_sent = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                try:
                    _stream_from_responses(events, model, self.wfile)
                except (BrokenPipeError, ConnectionResetError):
                    return
                except Exception as exc:
                    # HTTP status is already committed. Never emit a second
                    # status line or mark a partial tool call as successful.
                    _log(f"<<< stream error: {type(exc).__name__}")
                    self.wfile.write(_sse({"error": {"message": "Upstream stream failed"}}).encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return
                _log(f"<<< 200 streaming ({int((time.time() - started) * 1000)}ms)")
        except Exception as exc:
            _log(f"<<< exception: {type(exc).__name__}")
            if not self._headers_sent:
                self._json(502, {"error": {"message": "Invalid or unavailable upstream response"}})
            self.close_connection = True


def main():
    server = ThreadingHTTPServer((LISTEN_HOST, LISTEN_PORT), Handler)
    print(
        f"OpenCode Responses Bridge listening on "
        f"http://{LISTEN_HOST}:{LISTEN_PORT}/v1/chat/completions"
    )
    print(f"Upstream host: {urlsplit(UPSTREAM).hostname}")
    print(f"Log file: {LOG_PATH}")
    print(
        f"Debug mode: {'ON' if DEBUG else 'OFF — set BRIDGE_DEBUG=1 to log request bodies and write debug dumps'}"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()

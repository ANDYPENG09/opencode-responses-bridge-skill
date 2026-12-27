"""Offline HTTP tests. Run python3 -m unittest discover -s tests."""

import io
import json
import os
import tempfile
import unittest
from http.client import HTTPResponse
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from scripts import proxy


def events(*items):
    return b"".join(proxy._sse(item).encode() for item in items)


def chunks(body):
    lines = body.decode().strip().split("\n\n")
    assert lines.pop() == "data: [DONE]"
    return [json.loads(line[6:]) for line in lines]


class BridgeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.log = Path(temp.name) / "logs"
        settings = patch.multiple(
            proxy,
            LOG_DIR=str(self.log),
            LOG_PATH=self.log / "summary",
            FULL_UP_PATH=self.log / "request",
            FULL_ERR_PATH=self.log / "error",
            DEBUG=False,
            UPSTREAM="https://upstream.invalid/responses",
        )
        settings.start()
        self.addCleanup(settings.stop)
        opener = patch.object(proxy.urllib.request, "urlopen")
        self.open = opener.start()
        self.addCleanup(opener.stop)

    def request(self, body, headers=None, path="/v1/chat/completions"):
        # Feed an HTTP request through BaseHTTPRequestHandler without opening sockets.
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        if headers is None:
            headers = f"Content-Length: {len(body)}"
        raw = f"POST {path} HTTP/1.1\r\nHost: localhost\r\n{headers}\r\n\r\n".encode()
        sock = Mock()
        sock.makefile.return_value = io.BytesIO(raw + body)
        output = io.BytesIO()
        sock.sendall.side_effect = output.write
        handler = proxy.Handler(sock, ("127.0.0.1", 1), None)
        sock.makefile.return_value = io.BytesIO(output.getvalue())
        response = HTTPResponse(sock)
        response.begin()
        self.assertEqual(output.getvalue().count(b"HTTP/1.1 "), 1)
        if response.getheader("Content-Type") == "text/event-stream":
            self.assertEqual(response.getheader("Connection"), "close")
            self.assertTrue(handler.close_connection)
        return response.status, response.read()

    def upstream(self, data, mime="application/json"):
        if not isinstance(data, bytes):
            data = json.dumps(data).encode()
        response = io.BytesIO(data)
        response.getcode = lambda: 200
        response.headers = {"Content-Type": mime}
        self.open.return_value = response

    def stream(self, data):
        self.upstream(data, "text/event-stream; charset=utf-8")
        status, body = self.request({"messages": [], "stream": True})
        self.assertEqual(status, 200)
        return chunks(body)

    def test_history_tools_and_key_relay(self):
        self.upstream(
            {
                "output": [
                    {"type": "message", "content": [{"type": "output_text", "text": "好"}]},
                    {"type": "reasoning", "summary": [{"text": "summary"}]},
                ],
                "usage": {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7},
            }
        )
        req = {
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": "one"}]},
                {"role": "system", "content": "two"},
                {"role": "developer", "content": "rule"},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/png;base64,AA==",
                                "detail": "low",
                            },
                        }
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "old"}],
                    "tool_calls": [{"id": "c1", "function": {"name": "read", "arguments": "{}"}}],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "result"},
            ],
            "tools": [{"type": "function", "function": {"name": "read", "strict": False}}],
            "parallel_tool_calls": False,
        }
        body = json.dumps(req).encode()
        status, result = self.request(
            body,
            f"Content-Length: {len(body)}\r\nAuthorization: bearer demoBearerValue",
            "/chat/completions/",
        )
        self.assertEqual(status, 200)
        forwarded = self.open.call_args.args[0]
        self.assertEqual(forwarded.get_header("Authorization"), "Bearer demoBearerValue")
        self.assertNotIn("Authorization", forwarded.headers)
        payload = json.loads(forwarded.data)
        self.assertEqual(payload["instructions"], "one\n\ntwo")
        self.assertEqual(payload["input"][0]["role"], "developer")
        self.assertEqual(payload["input"][1]["content"][0]["detail"], "low")
        self.assertEqual(payload["input"][3]["content"][0]["type"], "output_text")
        self.assertEqual(payload["input"][-1]["call_id"], "c1")
        self.assertFalse(payload["tools"][0]["strict"])
        self.assertFalse(payload["parallel_tool_calls"])
        out = json.loads(result)
        self.assertEqual(out["choices"][0]["message"]["content"], "好")
        self.assertEqual(out["choices"][0]["message"]["reasoning_content"], "summary")
        self.assertEqual(out["usage"]["total_tokens"], 7)
        self.assertNotIn("result", (self.log / "summary").read_text())
        self.assertFalse((self.log / "request").exists())

    def test_bad_requests_rejected_before_forwarding(self):
        for body in (
            b"\xff",
            b"[",
            None,
            {},
            {"messages": [None]},
            {"messages": [], "stream": "false"},
            {"messages": [], "tools": [1]},
        ):
            with self.subTest(body=body):
                self.assertEqual(self.request(body)[0], 400)
        for header, code in [
            ("", 411),
            ("Content-Length: -1", 400),
            ("Content-Length: abc", 400),
            ("Content-Length: 1\r\nContent-Length: 2", 400),
            ("Transfer-Encoding: chunked", 400),
            ("Content-Length: 9999999999", 413),
            ("Content-Length: 55", 400),
        ]:
            with self.subTest(header=header):
                self.assertEqual(self.request(b"{}", header)[0], code)
        self.open.assert_not_called()

    def test_debug_redacts_sensitive_headers_and_echoed_token(self):
        body = b'{"messages":[]}'
        self.open.side_effect = HTTPError(
            "https://upstream.invalid",
            401,
            "denied",
            {},
            io.BytesIO(b'{"error":"demoBearerValue"}'),
        )
        with patch.object(proxy, "DEBUG", True):
            status, _ = self.request(
                body,
                f"Content-Length: {len(body)}\r\n"
                "Authorization: Bearer demoBearerValue\r\n"
                "X-Api-Key: example-key\r\nCookie: example-cookie",
            )
        self.assertEqual(status, 401)
        self.assertTrue((self.log / "error").exists())
        for file in self.log.iterdir():
            self.assertNotRegex(file.read_text(), "demoBearerValue|example-key|example-cookie")
            if os.name == "posix":
                self.assertEqual(file.stat().st_mode & 0o077, 0)

    @unittest.skipUnless(os.name == "posix", "requires symlinks")
    def test_no_logging_through_symlinks(self):
        target = self.log.parent / "target"
        target.write_text("keep")
        self.log.mkdir()
        (self.log / "summary").symlink_to(target)
        proxy._log("must not be appended")
        self.assertEqual(target.read_text(), "keep")

    def test_invalid_or_failed_json_is_not_a_completion(self):
        for result in (
            b"not JSON",
            {},
            [],
            {"status": "failed", "output": []},
            {"error": {"message": "failed"}, "output": []},
        ):
            with self.subTest(result=result):
                self.upstream(result)
                self.assertEqual(self.request({"messages": []})[0], 502)

    def test_transport_error_is_generic_and_does_not_expose_upstream_details(self):
        self.open.side_effect = ConnectionResetError("mock-private-url")
        status, body = self.request({"messages": [], "stream": True})
        self.assertEqual(status, 502)
        self.assertIn("error", json.loads(body))
        self.assertNotIn(b"mock-private-url", body)
        self.assertNotIn("mock-private-url", (self.log / "summary").read_text())

    def test_ambiguous_auth_is_not_forwarded(self):
        body = b'{"messages":[]}'
        status, _ = self.request(
            body, f"Content-Length: {len(body)}\r\nAuthorization: a\r\nAuthorization: b"
        )
        self.assertEqual(status, 400)
        self.open.assert_not_called()

    def test_final_only_tools_survive_streaming_and_json(self):
        result = {
            "output": [
                {
                    "type": "function_call",
                    "name": "read",
                    "id": "x",
                    "call_id": "call_1",
                    "arguments": "{}",
                }
            ]
        }
        self.upstream(result)
        status, data = self.request({"messages": []})
        self.assertEqual(status, 200)
        choice = json.loads(data)["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        parts = self.stream(events({"type": "response.completed", "response": result}))
        calls = parts[1]["choices"][0]["delta"]["tool_calls"]
        self.assertEqual(calls, [dict(choice["message"]["tool_calls"][0], index=0)])
        self.assertEqual(calls[0]["id"], "call_1")

    def test_json_fallback_for_streaming_client(self):
        self.upstream(
            {
                "output": [
                    {"type": "message", "content": [{"type": "output_text", "text": "ok"}]},
                ]
            }
        )
        status, response = self.request({"messages": [], "stream": True})
        self.assertEqual(status, 200)
        parts = chunks(response)
        self.assertEqual(parts[1]["choices"][0]["delta"]["content"], "ok")
        self.assertEqual(parts[-1]["choices"][0]["finish_reason"], "stop")

    def test_stream_terminal_stops_reading_and_does_not_repeat_text(self):
        parts = self.stream(
            events(
                {"type": "response.output_text.delta", "delta": "好"},
                {
                    "type": "response.completed",
                    "response": {
                        "output": [
                            {"type": "message", "content": [{"type": "output_text", "text": "好"}]}
                        ]
                    },
                },
                {"type": "response.output_text.delta", "delta": "unexpected"},
            )
        )
        self.assertEqual(len(parts), 3)
        self.assertEqual(parts[0]["choices"][0]["delta"], {"role": "assistant"})
        self.assertEqual(parts[1]["choices"][0]["delta"], {"content": "好"})
        self.assertEqual(parts[2]["choices"][0]["finish_reason"], "stop")

    def test_interleaved_function_calls(self):
        items = [
            {
                "type": "response.output_item.added",
                "item": {
                    "type": "function_call",
                    "id": k,
                    "call_id": "call_" + k,
                    "name": k,
                },
            }
            for k in ("a", "b")
        ]
        parts = self.stream(
            events(
                *items,
                {"type": "response.function_call_arguments.delta", "item_id": "b", "delta": "{"},
                {
                    "type": "response.function_call_arguments.done",
                    "item_id": "a",
                    "arguments": '{"x":1}',
                },
                {"type": "response.function_call_arguments.delta", "item_id": "b", "delta": "}"},
            )
            + b"data: [DONE]\n\n"
        )
        calls = parts[-2]["choices"][0]["delta"]["tool_calls"]
        self.assertEqual([c["id"] for c in calls], ["call_a", "call_b"])
        self.assertEqual([c["function"]["arguments"] for c in calls], ['{"x":1}', "{}"])
        self.assertEqual(parts[-1]["choices"][0]["finish_reason"], "tool_calls")

    def test_failed_or_broken_stream_never_delivers_partial_calls(self):
        start = events(
            {
                "type": "response.output_item.added",
                "item": {
                    "type": "function_call",
                    "id": "a",
                    "name": "x",
                    "arguments": "{",
                },
            }
        )
        for ending in (
            b"",
            b"data: bad\n\n",
            events({"type": "error"}),
            events({"type": "response.failed"}),
        ):
            with self.subTest(ending=ending):
                parts = self.stream(start + ending)
                self.assertEqual(len(parts), 2)
                self.assertIn("error", parts[-1])

    def test_incomplete_responses_do_not_emit_tools(self):
        for reason, finish in [
            ("max_output_tokens", "length"),
            ("content_filter", "content_filter"),
        ]:
            result = {
                "status": "incomplete",
                "incomplete_details": {"reason": reason},
                "output": [{"type": "function_call", "name": "x", "arguments": "{"}],
            }
            self.upstream(result)
            status, response = self.request({"messages": []})
            self.assertEqual(status, 200)
            choice = json.loads(response)["choices"][0]
            self.assertEqual(choice["finish_reason"], finish)
            self.assertNotIn("tool_calls", choice["message"])
            parts = self.stream(events({"type": "response.incomplete", "response": result}))
            self.assertEqual(len(parts), 2)
            self.assertEqual(parts[-1]["choices"][0]["finish_reason"], finish)

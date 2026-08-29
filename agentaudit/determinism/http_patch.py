"""Records/replays HTTP traffic made through ``requests`` and/or ``httpx``.

Design choice: instead of faking a raw socket at the ``http.client`` layer
(what a fully general recorder like vcrpy does, at real complexity cost), this
patches at the library-call boundary -- ``requests.adapters.HTTPAdapter.send``
and ``httpx.Client.send`` / ``httpx.AsyncClient.send``. That covers the two
HTTP stacks essentially every Python agent/LLM-SDK combination is built on
(``requests`` directly, and ``httpx`` underneath the OpenAI/Anthropic SDKs and
most modern async agent frameworks), at a fraction of the code, and it means
what gets recorded is exactly the request/response shape the agent's own code
sees -- no partial-read/streaming edge cases to get subtly wrong.

A call is matched to its recording by ``(method, url, body_hash)`` -- not by
headers, since headers commonly carry per-run nonces (request IDs, timestamps)
that shouldn't break the match. If an agent makes an HTTP call during replay
that wasn't made (in that shape) during recording, that's not silently
ignored: it's logged as a :class:`~agentaudit.determinism.cassette.LeakEvent`
and the real network call is allowed through, so the run can still finish and
the leak still shows up in the report.
"""
from __future__ import annotations

import hashlib
from typing import Any, Dict, Optional

from .cassette import Cassette


def _body_hash(body: Optional[bytes]) -> str:
    if not body:
        return "-"
    if isinstance(body, str):
        body = body.encode("utf-8", errors="replace")
    return hashlib.sha256(body).hexdigest()[:16]


def _make_key(method: str, url: str, body: Optional[bytes]) -> str:
    return f"{method.upper()} {url} body={_body_hash(body)}"


class HTTPRecorder:
    def __init__(self, cassette: Cassette):
        self.cassette = cassette
        self._patches = []

    def _patch(self, target, attr, replacement) -> None:
        original = getattr(target, attr)
        self._patches.append((target, attr, original))
        setattr(target, attr, replacement)

    def apply(self) -> None:
        self._patch_requests()
        self._patch_httpx()

    def restore(self) -> None:
        for target, attr, original in reversed(self._patches):
            setattr(target, attr, original)
        self._patches.clear()

    # -- requests -----------------------------------------------------
    def _patch_requests(self) -> None:
        try:
            import requests.adapters
        except ImportError:
            return

        cassette = self.cassette
        original_send = requests.adapters.HTTPAdapter.send

        def record_send(self_adapter, request, **kwargs):
            key = _make_key(request.method, request.url, request.body)
            response = original_send(self_adapter, request, **kwargs)
            if not kwargs.get("stream"):
                _ = response.content  # force full read into .content cache
            cassette.record(
                "http",
                key,
                {
                    "status_code": response.status_code,
                    "headers": dict(response.headers),
                    "content_hex": response.content.hex() if response.content else "",
                    "url": response.url,
                },
            )
            return response

        def replay_send(self_adapter, request, **kwargs):
            key = _make_key(request.method, request.url, request.body)
            hit, value = cassette.replay("http", key)
            if not hit:
                return original_send(self_adapter, request, **kwargs)
            resp = requests.models.Response()
            resp.status_code = value["status_code"]
            resp.headers.update(value["headers"])
            resp._content = bytes.fromhex(value["content_hex"])
            resp.url = value["url"]
            resp.request = request
            resp.reason = ""
            resp.encoding = requests.utils.get_encoding_from_headers(resp.headers)
            return resp

        fn = record_send if cassette.mode == "record" else replay_send
        self._patch(requests.adapters.HTTPAdapter, "send", fn)

    # -- httpx ----------------------------------------------------------
    def _patch_httpx(self) -> None:
        try:
            import httpx
        except ImportError:
            return

        cassette = self.cassette

        def _key_for(request) -> str:
            return _make_key(request.method, str(request.url), request.content)

        original_send = httpx.Client.send

        def record_send(self_client, request, **kwargs):
            key = _key_for(request)
            response = original_send(self_client, request, **kwargs)
            response.read()
            cassette.record(
                "http",
                key,
                {
                    "status_code": response.status_code,
                    "headers": response.headers.multi_items(),
                    "content_hex": response.content.hex() if response.content else "",
                },
            )
            return response

        def replay_send(self_client, request, **kwargs):
            key = _key_for(request)
            hit, value = cassette.replay("http", key)
            if not hit:
                return original_send(self_client, request, **kwargs)
            return httpx.Response(
                status_code=value["status_code"],
                headers=value["headers"],
                content=bytes.fromhex(value["content_hex"]),
                request=request,
            )

        fn = record_send if cassette.mode == "record" else replay_send
        self._patch(httpx.Client, "send", fn)

        if hasattr(httpx, "AsyncClient"):
            original_asend = httpx.AsyncClient.send

            async def record_asend(self_client, request, **kwargs):
                key = _key_for(request)
                response = await original_asend(self_client, request, **kwargs)
                await response.aread()
                cassette.record(
                    "http",
                    key,
                    {
                        "status_code": response.status_code,
                        "headers": response.headers.multi_items(),
                        "content_hex": response.content.hex() if response.content else "",
                    },
                )
                return response

            async def replay_asend(self_client, request, **kwargs):
                key = _key_for(request)
                hit, value = cassette.replay("http", key)
                if not hit:
                    return await original_asend(self_client, request, **kwargs)
                return httpx.Response(
                    status_code=value["status_code"],
                    headers=value["headers"],
                    content=bytes.fromhex(value["content_hex"]),
                    request=request,
                )

            fn = record_asend if cassette.mode == "record" else replay_asend
            self._patch(httpx.AsyncClient, "send", fn)

    def __enter__(self) -> "HTTPRecorder":
        self.apply()
        return self

    def __exit__(self, *exc) -> None:
        self.restore()

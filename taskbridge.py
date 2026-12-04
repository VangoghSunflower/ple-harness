# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Serve-protocol plumbing for a PLEBench harness (`docs/protocol.md`).

Provides the WebSocket server, one `Session` per task, a local HTTP `Relay`
giving subprocess agents access to the task container, and an `MCPClient` for
the task's MCP servers:

    import taskbridge

    async def solve(session):
        result = await session.exec("ls -la")
        ...
        return "Wrote /app/output/report.md: ..."     # the final message

    taskbridge.run(solve)                             # listens on $PORT

Uses only the Python standard library plus `websockets`. Copy this file into
your submission.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import dataclasses
import itertools
import json
import math
import os
import re
import secrets
import signal
import sys
import time
from typing import Any
import urllib.parse

from websockets.asyncio.server import serve as _ws_serve
from websockets.exceptions import ConnectionClosed

# Limits the evaluator enforces (docs/protocol.md). It counts a message past one
# of them as malformed, or closes the connection.
MAX_FRAME = 16 << 20  # one message, in either direction
MAX_HTTP_BYTES = 10_000_000  # an http request's body
MAX_WRITE_BYTES = 10_000_000  # one write_file's data
# limits.exec_timeout_sec: a longer exec or http timeout is cut to this
MAX_TIMEOUT_SEC = 600
HTTP_METHODS = ("GET", "POST", "DELETE", "PUT", "PATCH", "HEAD", "OPTIONS")

# This file's own limits.
# a longer final message is cut, so that done fits in one message
MAX_FINAL_CHARS = 1_000_000
# write_file sends a larger file in parts of this size, under MAX_WRITE_BYTES
WRITE_CHUNK = 4 << 20
MAX_LINE = 32 << 20  # run_process skips a longer line of subprocess output
MAX_HEAD = 64 << 10  # the Relay's limit on a request line and headers
# and on a body (a write_file body holds a whole file as base64 JSON)
MAX_BODY = 64 << 20


class Cancelled(Exception):  # pylint: disable=g-bad-exception-name
  """Raised when the evaluator cancels the task or closes the connection."""


class TaskError(Exception):
  """Raised when the evaluator returns `ok: false` or a request is invalid."""


class Session:
  """One task session; requests may run concurrently and await their results."""

  def __init__(self, ws: Any, task: dict[str, Any]):
    self.ws = ws
    self.task = task
    self.instruction: str = task["instruction"]
    self.workdir: str = task.get("workdir") or "/"
    limits, servers = task.get("limits"), task.get("mcp_servers")
    self.limits: dict[str, Any] = limits if isinstance(limits, dict) else {}
    self.mcp_servers: list[dict[str, Any]] = (
        [s for s in servers if isinstance(s, dict)]
        if isinstance(servers, list)
        else []
    )
    budget = self.limits.get("agent_timeout_sec")
    self.deadline = (
        time.monotonic() + budget
        if isinstance(budget, (int, float)) and budget > 0
        else None
    )
    self.final_message = ""
    self.cancelled = asyncio.Event()
    self._ids = itertools.count(1)
    self._waiting: dict[str, asyncio.Future[dict[str, Any]]] = {}
    self._lock = asyncio.Lock()

  def time_left(self) -> float | None:
    """Returns remaining seconds before the task deadline, or `None`."""
    return None if self.deadline is None else self.deadline - time.monotonic()

  async def send(self, message: dict[str, Any]) -> None:
    await self._send(_frame(message))

  async def _send(self, frame: str) -> None:
    async with self._lock:
      await self.ws.send(frame)

  async def _read(self) -> None:
    try:
      async for frame in self.ws:
        try:
          msg = json.loads(frame)
        except ValueError:
          msg = None
        if not isinstance(msg, dict):
          print(
              "taskbridge: skipped a frame that is not a JSON object:"
              f" {str(frame)[:200]!r}",
              file=sys.stderr,
              flush=True,
          )
          continue
        rid = msg.get("id")
        if (
            msg.get("type") == "result"
            and isinstance(rid, str)
            and rid in self._waiting
        ):
          future = self._waiting.pop(rid)
          if not future.done():
            future.set_result(msg)
        elif msg.get("type") == "cancel":
          break
    except ConnectionClosed:
      pass
    except Exception as exc:  # pylint: disable=broad-exception-caught
      print(
          "taskbridge: stopped reading the evaluator's messages:"
          f" {type(exc).__name__}: {exc}",
          file=sys.stderr,
          flush=True,
      )
    finally:
      self.cancelled.set()
      for future in self._waiting.values():
        if not future.done():
          future.set_exception(Cancelled())
      self._waiting.clear()

  async def request(self, kind: str, **fields: Any) -> dict[str, Any]:
    if self.cancelled.is_set():
      raise Cancelled()
    rid = str(next(self._ids))
    message = {
        "type": kind,
        "id": rid,
        **{k: v for k, v in fields.items() if v is not None},
    }
    frame = _frame(message)
    future = asyncio.get_running_loop().create_future()
    self._waiting[rid] = future
    try:
      try:
        await self._send(frame)
      except ConnectionClosed:
        self.cancelled.set()
        if future.done() and not future.cancelled():
          future.exception()
        raise Cancelled() from None
      return await future
    finally:
      self._waiting.pop(rid, None)

  async def exec(self, command: str, timeout_sec: int = 120) -> dict[str, Any]:
    result = await self.request(
        "exec",
        command=_text("exec: the command", command),
        timeout_sec=_seconds(timeout_sec),
    )
    if not result.get("ok", True):
      raise TaskError(result.get("error"))
    return result

  async def read_file(self, path: str) -> bytes:
    result = await self.read_result(path)
    if not result.get("ok"):
      raise TaskError(result.get("error"))
    if result.get("truncated"):
      raise TaskError(
          f"{path} is {result.get('size')} bytes, over the 10 MB a read"
          " returns; read it in parts"
      )
    return base64.b64decode(result["content_b64"])

  async def read_result(self, path: str) -> dict[str, Any]:
    return await self.request(
        "read_file", path=_text("read_file: the path", path)
    )

  async def write_file(
      self, path: str, data: bytes | str, append: bool = False
  ) -> int:
    path = _text("write_file: the path", path)
    if not isinstance(data, (bytes, bytearray, str)):
      raise TaskError("write_file: the data is bytes or text")
    data = data.encode() if isinstance(data, str) else bytes(data)
    size = 0
    for start in range(0, max(len(data), 1), WRITE_CHUNK):
      chunk = data[start : start + WRITE_CHUNK]
      result = await self.request(
          "write_file",
          path=path,
          append=bool(append) or start > 0,
          content_b64=base64.b64encode(chunk).decode(),
      )
      if not result.get("ok"):
        raise TaskError(result.get("error"))
      size = result.get("size", size)
    return size

  async def http(
      self,
      url: str,
      method: str = "POST",
      headers: dict[str, str] | None = None,
      body: bytes = b"",
      timeout_sec: int = 120,
  ) -> dict[str, Any]:
    url = _text("http: the url", url)
    if not mcp_allows(url, self.mcp_servers):
      raise TaskError(
          f"http: {url} is not one of the task's MCP servers, nor a path"
          " under one"
      )
    method = str(method or "GET").upper()
    if method not in HTTP_METHODS:
      raise TaskError(f"http: the method is one of {', '.join(HTTP_METHODS)}")
    headers = headers or {}
    if not isinstance(headers, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in headers.items()
    ):
      raise TaskError("http: the headers are names and values, as text")
    for k, v in headers.items():
      _text("http: a header", f"{k}:{v}")
    if not isinstance(body, (bytes, bytearray)):
      raise TaskError("http: the body is bytes")
    if len(body) > MAX_HTTP_BYTES:
      raise TaskError(
          f"http: the body is {len(body)} bytes, over the {MAX_HTTP_BYTES} an"
          " http request carries"
      )
    result = await self.request(
        "http",
        url=url,
        method=method,
        headers=headers,
        timeout_sec=_seconds(timeout_sec),
        body_b64=base64.b64encode(body).decode(),
    )
    if not result.get("ok", True):
      raise TaskError(result.get("error"))
    return {
        "status": result["status"],
        "headers": result.get("headers") or {},
        "body": base64.b64decode(result.get("body_b64") or ""),
        "truncated": bool(result.get("truncated")),
    }

  async def log(self, text: str) -> None:
    with contextlib.suppress(ConnectionClosed):
      await self.send({"type": "log", "text": text[:20000]})

  async def usage(
      self,
      model: str,
      input_tokens: int = 0,
      output_tokens: int = 0,
      cache_read_tokens: int = 0,
  ) -> None:
    with contextlib.suppress(ConnectionClosed):
      await self.send({
          "type": "usage",
          "model": model,
          "input_tokens": positive_int(input_tokens, 0),
          "output_tokens": positive_int(output_tokens, 0),
          "cache_read_tokens": positive_int(cache_read_tokens, 0),
      })


def _frame(message: dict[str, Any]) -> str:
  frame = json.dumps(message)
  if len(frame) > MAX_FRAME:
    hint = (
        "write a long script with write_file and run that"
        if message.get("type") == "exec"
        else "send less"
    )
    raise TaskError(
        f"{message.get('type')}: the message is {len(frame)} bytes, over the"
        f" protocol's {MAX_FRAME >> 20} MiB; {hint}"
    )
  return frame


def _final(text: str) -> str:
  if len(text) <= MAX_FINAL_CHARS:
    return text
  return text[:MAX_FINAL_CHARS] + "\n[... the rest of this message was cut]"


def _text(what: str, value: Any) -> str:
  if not isinstance(value, str) or not value:
    raise TaskError(f"{what} is empty or not text")
  if "\x00" in value:
    raise TaskError(f"{what} holds a NUL byte")
  try:
    value.encode("utf-8")
  except UnicodeEncodeError:
    raise TaskError(
        f"{what} is not valid UTF-8 (an unpaired surrogate)"
    ) from None
  return value


def _seconds(value: Any) -> int:
  if value is None:
    return 120
  if (
      isinstance(value, bool)
      or not isinstance(value, (int, float))
      or (isinstance(value, float) and not math.isfinite(value))
  ):
    raise TaskError("timeout_sec is a number of seconds")
  return min(max(1, int(value)), MAX_TIMEOUT_SEC)


def mcp_allows(url: str, servers: list[dict[str, Any]]) -> bool:
  try:
    path = urllib.parse.urlsplit(url).path
  except ValueError:
    return False
  decoded = urllib.parse.unquote(path)
  if (
      "%2f" in path.lower()
      or "%5c" in path.lower()
      or "\\" in path
      or ";" in decoded
      or {".", ".."} & set(decoded.split("/"))
  ):
    return False
  for server in servers:
    base = str(server.get("url") or "")
    if base and (
        url == base
        or ("?" not in base and url.startswith(base + "?"))
        or url.startswith(base.rstrip("/") + "/")
    ):
      return True
  return False


async def _session(ws: Any, handler: Any) -> None:
  try:
    task = json.loads(await ws.recv())
  except ConnectionClosed:
    return
  except ValueError:
    task = None
  if (
      not isinstance(task, dict)
      or task.get("type") != "task"
      or not isinstance(task.get("instruction"), str)
  ):
    with contextlib.suppress(ConnectionClosed):
      await ws.send(
          json.dumps(
              {"type": "error", "message": "expected a task message first"}
          )
      )
    return
  session = Session(ws, task)
  reader = asyncio.create_task(
      session._read()  # pylint: disable=protected-access
  )
  work = asyncio.create_task(handler(session))
  stop = asyncio.create_task(session.cancelled.wait())
  try:
    done, _ = await asyncio.wait(
        {work, stop}, return_when=asyncio.FIRST_COMPLETED
    )
    exc = (
        work.exception()
        if work in done and not work.cancelled()
        else Cancelled()
    )
    if exc is None:
      answer = work.result()
      await session.send({
          "type": "done",
          "final_message": _final(
              answer
              if isinstance(answer, str) and answer
              else session.final_message
          ),
      })
    elif not isinstance(exc, Cancelled):
      print(
          f"harness error: {type(exc).__name__}: {exc}",
          file=sys.stderr,
          flush=True,
      )
      if session.final_message:
        await session.log(
            f"harness error after its summary: {type(exc).__name__}: {exc}"[
                :2000
            ]
        )
        await session.send(
            {"type": "done", "final_message": _final(session.final_message)}
        )
      else:
        await session.send(
            {"type": "error", "message": f"{type(exc).__name__}: {exc}"[:2000]}
        )
    else:
      await asyncio.wait({work}, timeout=2)
      if not work.done():
        work.cancel()
        await asyncio.wait({work}, timeout=6)
      answer = (
          work.result()
          if work.done() and not work.cancelled() and work.exception() is None
          else None
      )
      final = (
          answer
          if isinstance(answer, str) and answer
          else session.final_message
      )
      await session.send({
          "type": "done",
          "final_message": _final(final or "(stopped: time is up)"),
      })
  except ConnectionClosed:
    pass
  finally:
    for t in (work, stop, reader):
      t.cancel()


async def serve_forever(handler: Any, port: int | None = None) -> None:
  port = int(port or os.environ.get("PORT", 8765))

  async def on_connect(ws):
    await _session(ws, handler)

  async with _ws_serve(
      on_connect, "0.0.0.0", port, max_size=MAX_FRAME, ping_interval=None
  ):
    print(f"listening on {port}", flush=True)
    await asyncio.Future()


def run(handler: Any, port: int | None = None) -> None:
  with contextlib.suppress(KeyboardInterrupt):
    asyncio.run(serve_forever(handler, port))


class Relay:
  """Local HTTP relay giving subprocess agents access to the task container."""

  def __init__(self, session: Session):
    self.session = session
    self.token = secrets.token_hex(16)
    self.url = ""
    self._server = None

  async def __aenter__(self) -> Relay:
    self._server = await asyncio.start_server(
        self._handle, "127.0.0.1", 0, limit=MAX_HEAD
    )
    port = self._server.sockets[0].getsockname()[1]
    self.url = f"http://127.0.0.1:{port}/{self.token}"
    return self

  async def __aexit__(self, *exc) -> None:
    self._server.close()
    with contextlib.suppress(Exception):
      await asyncio.wait_for(self._server.wait_closed(), 2)

  def mcp_url(self, name: str) -> str:
    return f"{self.url}/mcp/{urllib.parse.quote(name, safe='')}/"

  def env(self, base: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base is None else base)
    env["TASK_RELAY_URL"] = self.url
    local = "127.0.0.1,localhost"
    env["NO_PROXY"] = env["no_proxy"] = (
        f"{local},{env['NO_PROXY']}" if env.get("NO_PROXY") else local
    )
    return env

  async def _handle(
      self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
  ) -> None:
    try:
      method, path, query, headers, body = await _read_request(reader, writer)
      status, out_headers, payload = await self._route(
          method, path, query, headers, body
      )
    except BadRequest as exc:
      status, out_headers = exc.status, {"Content-Type": "application/json"}
      payload = json.dumps({"error": str(exc)}).encode()
    except asyncio.IncompleteReadError:
      status, out_headers = 400, {"Content-Type": "application/json"}
      payload = b'{"error": "the request ended before its body did"}'
    except Cancelled:
      status, out_headers, payload = (
          503,
          {"Content-Type": "application/json"},
          b'{"error": "cancelled"}',
      )
    except Exception as exc:  # pylint: disable=broad-exception-caught
      status, out_headers = 500, {"Content-Type": "application/json"}
      payload = json.dumps({"error": f"{type(exc).__name__}: {exc}"}).encode()
    head = f"HTTP/1.1 {status} {_REASONS.get(status, 'OK')}\r\n"
    out_headers = {
        **out_headers,
        "Content-Length": str(len(payload)),
        "Connection": "close",
    }
    head += "".join(f"{k}: {v}\r\n" for k, v in out_headers.items()) + "\r\n"
    with contextlib.suppress(Exception):
      writer.write(head.encode("latin-1") + payload)
      await writer.drain()
    writer.close()

  async def _route(
      self,
      method: str,
      path: str,
      query: str,
      headers: dict[str, str],
      body: bytes,
  ) -> tuple[int, dict[str, str], bytes]:
    prefix = f"/{self.token}/"
    if not path.startswith(prefix):
      return 404, {}, b""
    route = path[len(prefix):]
    if route.startswith("mcp/"):
      return await self._mcp(method, route[4:], query, headers, body)
    if method != "POST" or route not in ("exec", "read_file", "write_file"):
      return 404, {}, b""
    try:
      fields = json.loads(body or b"{}")
    except ValueError:
      fields = None
    if not isinstance(fields, dict):
      return (
          400,
          {"Content-Type": "application/json"},
          b'{"error": "the body is a JSON object"}',
      )
    try:
      if route == "exec":
        result = await self.session.exec(
            fields.get("command"), fields.get("timeout_sec", 120)
        )
      elif route == "read_file":
        result = await self.session.read_result(fields.get("path"))
      else:
        encoded = fields.get("content_b64")
        if not isinstance(encoded, str):
          raise TaskError(
              'write_file: content_b64 is required, as base64 text ("" writes'
              " an empty file)"
          )
        try:
          data = base64.b64decode(encoded, validate=True)
        except ValueError:
          raise TaskError(
              "write_file: content_b64 is not base64 text"
          ) from None
        result = {
            "ok": True,
            "size": await self.session.write_file(
                fields.get("path"), data, bool(fields.get("append"))
            ),
        }
    except TaskError as exc:
      result = {"ok": False, "error": str(exc)}
    result = {k: v for k, v in result.items() if k not in ("type", "id")}
    return (
        200,
        {"Content-Type": "application/json"},
        json.dumps(result).encode(),
    )

  async def _mcp(
      self,
      method: str,
      rest: str,
      query: str,
      headers: dict[str, str],
      body: bytes,
  ) -> tuple[int, dict[str, str], bytes]:
    name, _, tail = rest.partition("/")
    server = next(
        (
            s
            for s in self.session.mcp_servers
            if s.get("name") == urllib.parse.unquote(name)
        ),
        None,
    )
    if server is None:
      return 404, {}, b"no such MCP server"
    if method == "GET" or method not in HTTP_METHODS:
      return (
          405,
          {"Allow": ", ".join(m for m in HTTP_METHODS if m != "GET")},
          b"",
      )
    if len(body) > MAX_HTTP_BYTES:
      return (
          413,
          {"Content-Type": "application/json"},
          json.dumps({
              "error": (
                  f"the body is over the {MAX_HTTP_BYTES} bytes an http request"
                  " carries"
              )
          }).encode(),
      )
    keep = (
        "content-type",
        "accept",
        "mcp-session-id",
        "mcp-protocol-version",
        "authorization",
        "last-event-id",
    )
    forward = {k: v for k, v in headers.items() if k.lower() in keep}
    try:
      reply = await self.session.http(
          mcp_target(str(server.get("url") or ""), tail, query),
          method=method,
          headers=forward,
          body=body,
          timeout_sec=MAX_TIMEOUT_SEC,
      )
    except TaskError as exc:
      return (
          400,
          {"Content-Type": "application/json"},
          json.dumps({"error": str(exc)}).encode(),
      )
    if reply["truncated"]:
      return (
          502,
          {},
          b"the MCP server's response is larger than the protocol carries",
      )
    back = {
        k: v
        for k, v in reply["headers"].items()
        if k.lower()
        in ("content-type", "mcp-session-id", "mcp-protocol-version")
    }
    return reply["status"], back, reply["body"]


def mcp_target(server_url: str, tail: str, query: str) -> str:
  if not tail and not query:
    return server_url
  parts = urllib.parse.urlsplit(server_url)
  if parts.query:
    raise TaskError(
        f"{server_url} has a query of its own, so the evaluator accepts it only"
        " without a path or query added"
    )
  path = f"{parts.path.rstrip('/')}/{tail}" if tail else parts.path
  return urllib.parse.urlunsplit(parts._replace(path=path, query=query))


class MCPError(RuntimeError):
  """Raised when an MCP server returns an HTTP/JSON-RPC error or bad reply."""


class MCPClient:
  """Streamable-HTTP MCP client calling a task's MCP server via `Session.http`."""

  VERSION = "2025-06-18"

  def __init__(
      self,
      session: Session,
      url: str,
      *,
      client: str = "harness",
      timeout_sec: int = 300,
  ):
    self.session, self.url, self.client, self.timeout_sec = (
        session,
        url,
        client,
        timeout_sec,
    )
    self.headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    self._ids = itertools.count(1)

  async def rpc(
      self,
      method: str,
      params: dict[str, Any] | None = None,
      notify: bool = False,
  ) -> dict[str, Any] | None:
    message = {
        "jsonrpc": "2.0",
        "method": method,
        **({"params": params} if params is not None else {}),
    }
    if not notify:
      message["id"] = next(self._ids)
    reply = await self.session.http(
        self.url,
        "POST",
        dict(self.headers),
        json.dumps(message).encode(),
        timeout_sec=self.timeout_sec,
    )
    if reply.get("truncated"):
      raise MCPError(
          f"{method}: the answer is larger than the protocol carries"
      )
    for key, value in reply["headers"].items():
      if key.lower() == "mcp-session-id":
        self.headers["Mcp-Session-Id"] = value
    if notify:
      return None
    body = reply["body"].decode("utf-8", "replace")
    if reply["status"] >= 400:
      raise MCPError(f"{method}: HTTP {reply['status']}: {body[:300]!r}")
    for answer in self.messages(body):
      if answer.get("id") == message["id"]:
        if "error" in answer:
          raise MCPError(f"{method}: {answer['error']}")
        return (
            answer["result"] if isinstance(answer.get("result"), dict) else {}
        )
    raise MCPError(f"{method}: no answer in {body[:300]!r}")

  @staticmethod
  def messages(body: str) -> list[dict[str, Any]]:
    text = body.strip()
    if text.startswith(("{", "[")):
      chunks = [text]
    else:
      chunks = [
          "\n".join(
              line[5:].lstrip()
              for line in block.splitlines()
              if line.startswith("data:")
          )
          for block in re.split(r"\r?\n\r?\n", text)
      ]
    found = []
    for chunk in filter(None, chunks):
      try:
        data = json.loads(chunk)
      except ValueError:
        continue
      found += [
          m
          for m in (data if isinstance(data, list) else [data])
          if isinstance(m, dict)
      ]
    return found

  async def initialize(self) -> dict[str, Any]:
    result = await self.rpc(
        "initialize",
        {
            "protocolVersion": self.VERSION,
            "capabilities": {},
            "clientInfo": {"name": self.client, "version": "1.0"},
        },
    )
    version = result.get("protocolVersion")
    self.headers["MCP-Protocol-Version"] = (
        version if isinstance(version, str) and version else self.VERSION
    )
    await self.rpc("notifications/initialized", notify=True)
    return result

  async def list_tools(self, max_pages: int = 100) -> list[dict[str, Any]]:
    tools, cursor = [], None
    for _ in range(max_pages):
      page = await self.rpc("tools/list", {"cursor": cursor} if cursor else {})
      found = page.get("tools") if isinstance(page.get("tools"), list) else []
      tools += [
          {
              **t,
              "description": str(t.get("description") or ""),
              "inputSchema": (
                  t["inputSchema"]
                  if isinstance(t.get("inputSchema"), dict)
                  else {}
              ),
          }
          for t in found
          if isinstance(t, dict)
          and isinstance(t.get("name"), str)
          and t["name"]
      ]
      cursor = page.get("nextCursor")
      if not cursor:
        break
    return tools

  async def call_tool(
      self, name: str, arguments: dict[str, Any]
  ) -> dict[str, Any]:
    return await self.rpc("tools/call", {"name": name, "arguments": arguments})


_REASONS = {
    200: "OK",
    202: "Accepted",
    400: "Bad Request",
    404: "Not Found",
    405: "Method Not Allowed",
    413: "Content Too Large",
    417: "Expectation Failed",
    500: "Internal Server Error",
    502: "Bad Gateway",
    503: "Service Unavailable",
}
_TOKEN = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")
_CTL = re.compile(r"[\x00-\x08\x0a-\x1f\x7f]")
_TARGET = re.compile(r"/[!-~]*")
_CHUNK_LINE = re.compile(rb"([0-9A-Fa-f]{1,16})(;[\t\x20-\x7e]*)?\r\n")


class BadRequest(Exception):  # pylint: disable=g-bad-exception-name
  def __init__(self, status: int, message: str):
    super().__init__(message)
    self.status = status


def _fields(header_lines: list[str]) -> list[tuple[str, str]]:
  out = []
  for line in header_lines:
    name, sep, value = line.partition(":")
    if not sep or not _TOKEN.fullmatch(name) or _CTL.search(value):
      raise BadRequest(400, "a malformed or folded header line")
    out.append((name, value.strip(" \t")))
  return out


async def _read_request(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter
) -> tuple[str, str, str, dict[str, str], bytes]:
  try:
    head = await reader.readuntil(b"\r\n\r\n")
  except asyncio.LimitOverrunError:
    raise BadRequest(
        400, f"the request head is larger than {MAX_HEAD >> 10} KiB"
    ) from None
  line, *raw_headers = head[:-4].decode("latin-1").split("\r\n")
  parts = line.split(" ")
  if (
      len(parts) != 3
      or not _TOKEN.fullmatch(parts[0])
      or parts[2] not in ("HTTP/1.0", "HTTP/1.1")
      or not _TARGET.fullmatch(parts[1])
  ):
    raise BadRequest(400, "not an HTTP/1.x request line")
  method, target, version = parts
  fields = _fields(raw_headers)
  lengths, codings, expect = (
      [v for k, v in fields if k.lower() == key]
      for key in ("content-length", "transfer-encoding", "expect")
  )
  if lengths and codings:
    raise BadRequest(400, "both Content-Length and Transfer-Encoding")
  if codings and (len(codings) > 1 or codings[0].lower() != "chunked"):
    raise BadRequest(400, "Transfer-Encoding other than chunked")
  if lengths and (
      len(set(lengths)) > 1
      or not (lengths[0].isascii() and lengths[0].isdigit())
  ):
    raise BadRequest(400, "a malformed Content-Length")
  length = int(lengths[0]) if lengths else 0
  too_large = f"the body is larger than {MAX_BODY >> 20} MiB"
  if expect and version == "HTTP/1.1":
    if (
        len(expect) > 1
        or expect[0].lower() != "100-continue"
        or length > MAX_BODY
    ):
      raise BadRequest(
          417, too_large if length > MAX_BODY else "only Expect: 100-continue"
      )
    writer.write(b"HTTP/1.1 100 Continue\r\n\r\n")
    await writer.drain()
  if length > MAX_BODY:
    raise BadRequest(413, too_large)
  body = await _chunked(reader) if codings else await reader.readexactly(length)
  target = urllib.parse.urlsplit(target)
  return method.upper(), target.path, target.query, dict(fields), body


async def _chunked(reader: asyncio.StreamReader) -> bytes:
  body = bytearray()
  while True:
    try:
      m = _CHUNK_LINE.fullmatch(await reader.readuntil(b"\r\n"))
    except asyncio.LimitOverrunError:
      m = None
    if m is None:
      raise BadRequest(400, "a malformed chunk-size line")
    size = int(m.group(1), 16)
    if size == 0:
      break
    if len(body) + size > MAX_BODY:
      raise BadRequest(413, f"the body is larger than {MAX_BODY >> 20} MiB")
    body += await reader.readexactly(size)
    if await reader.readexactly(2) != b"\r\n":
      raise BadRequest(400, "chunk data that does not end where its size says")
  trailers = []
  while True:
    try:
      line = await reader.readuntil(b"\r\n")
    except asyncio.LimitOverrunError:
      raise BadRequest(400, "a trailer line that is too long") from None
    if line == b"\r\n":
      break
    trailers.append(line[:-2].decode("latin-1"))
    if len(trailers) > 100:
      raise BadRequest(400, "too many trailer lines")
  _fields(trailers)
  return bytes(body)


@dataclasses.dataclass
class Finished:
  """Exit status and captured stderr tail of a finished agent subprocess."""

  code: int
  stderr: str
  stopped: bool = False


async def lines(stream: asyncio.StreamReader, max_line: int = MAX_LINE):
  buf, skipping = bytearray(), False
  while chunk := await stream.read(1 << 20):
    buf += chunk
    start = 0
    while (end := buf.find(b"\n", start)) >= 0:
      if not skipping and end - start <= max_line:
        yield bytes(buf[start:end])
      skipping, start = False, end + 1
    del buf[:start]
    if len(buf) > max_line:
      buf.clear()
      skipping = True
  if buf and not skipping:
    yield bytes(buf)


def positive_int(value: Any, default: int, cap: int | None = None) -> int:
  number = 0.0
  if isinstance(value, int) and not isinstance(value, bool):
    number = value
  elif not isinstance(value, bool):
    with contextlib.suppress(TypeError, ValueError, OverflowError):
      number = float(value)
  limit = math.ceil(number) if 0 < number < math.inf else default
  return limit if cap is None else min(limit, cap)


def time_share(
    left: float | None, reserve: float, fraction: float = 0.25
) -> float | None:
  if left is None:
    return None
  left = max(left, 0.0)
  return left - min(reserve, left * fraction)


async def run_process(
    argv: list[str],
    session: Session,
    *,
    env: dict[str, str] | None = None,
    cwd: str | None = None,
    stdin: bytes | None = None,
    on_line: Any = None,
    stop_before_sec: float = 60,
    log_prefix: str = "",
) -> Finished:
  pipe, devnull = asyncio.subprocess.PIPE, asyncio.subprocess.DEVNULL
  proc = await asyncio.create_subprocess_exec(
      *argv,
      env=env,
      cwd=cwd,
      start_new_session=True,
      stdin=devnull if stdin is None else pipe,
      stdout=devnull if on_line is None else pipe,
      stderr=pipe,
  )
  err: list[str] = []

  async def feed():
    with contextlib.suppress(ConnectionError):
      proc.stdin.write(stdin)
      await proc.stdin.drain()
      proc.stdin.close()

  async def pump_out():
    async for line in lines(proc.stdout):
      with contextlib.suppress(Exception):
        await on_line(line)

  async def pump_err():
    async for line in lines(proc.stderr):
      text = line.decode("utf-8", "replace").rstrip()
      err.append(text[:2000])
      del err[:-50]
      print(f"{log_prefix}{text}", file=sys.stderr, flush=True)
      if text:
        await session.log(f"{log_prefix}{text}"[:2000])

  pumps = asyncio.gather(
      pump_err(),
      *([pump_out()] if on_line else []),
      *([feed()] if stdin is not None else []),
  )
  left = session.time_left()
  run_for = time_share(left, stop_before_sec)
  stopped = False
  try:
    await asyncio.wait_for(asyncio.shield(proc.wait()), run_for)
  except asyncio.TimeoutError:
    stopped = True
    await session.log(
        f"{log_prefix}stopped {max(left, 0) - run_for:.0f} s before the time"
        " limit"
    )
  finally:
    await asyncio.shield(_stop(proc))
    with contextlib.suppress(Exception):
      await asyncio.wait_for(pumps, 10)
  code = proc.returncode if proc.returncode is not None and not stopped else -1
  return Finished(code, "\n".join(err), stopped)


async def _stop(proc: Any) -> None:
  with contextlib.suppress(ProcessLookupError):
    os.killpg(proc.pid, signal.SIGTERM)
  with contextlib.suppress(asyncio.TimeoutError):
    await asyncio.wait_for(proc.wait(), 5)
  with contextlib.suppress(ProcessLookupError):
    os.killpg(proc.pid, signal.SIGKILL)
  await proc.wait()

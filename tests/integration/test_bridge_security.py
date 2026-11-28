"""Bridge security (M3 Done): loopback only, Origin/Host checks, session token, strict schema."""

from __future__ import annotations

import contextlib
import json
import socket
import stat
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.http11 import Request
from websockets.sync.client import ClientConnection, connect

from core.bridge import (
    CLIENT_QUEUE_SIZE,
    CLOSE_AUTH_FAILED,
    MAX_CLIENTS,
    Bridge,
    BridgeError,
    BridgeSettings,
    loopback_socket,
)
from core.events import BridgeCommand, BridgeInbound, BridgeMessage, BridgeOutbound
from executor.audit import AuditLog

ORIGIN = "tauri://localhost"

# Tests keep raw client connections open on purpose (to observe server-side closes).
pytestmark = pytest.mark.filterwarnings("ignore:connect\\(\\) must be used as a context manager")


class Harness:
    """A running bridge plus helpers to connect as the UI."""

    def __init__(self, bridge: Bridge, commands: list[BridgeCommand], audit: AuditLog) -> None:
        self.bridge = bridge
        self.commands = commands
        self.audit = audit
        self.clients: list[ClientConnection] = []

    @property
    def url(self) -> str:
        return f"ws://127.0.0.1:{self.bridge.port}"

    @property
    def token(self) -> str:
        return self.bridge.settings.token_path.read_text(encoding="utf-8")

    def connect(self, origin: str | None = ORIGIN, **kwargs: Any) -> ClientConnection:
        ws = connect(self.url, origin=origin, open_timeout=2, **kwargs)  # type: ignore[arg-type]
        self.clients.append(ws)
        return ws

    def login(self) -> ClientConnection:
        ws = self.connect()
        send(ws, "auth", {"token": self.token})
        hello = recv(ws)
        assert hello["type"] == "hello" and hello["data"]["protocol"] == 1
        return ws


def send(ws: ClientConnection, kind: str, data: dict[str, Any] | None = None, **env: Any) -> None:
    ws.send(
        json.dumps({"v": 1, "type": kind, "id": env.pop("id", "m1"), "data": data or {}, **env})
    )


def recv(ws: ClientConnection, timeout: float = 2.0) -> dict[str, Any]:
    return json.loads(ws.recv(timeout))


def recv_until(ws: ClientConnection, kind: str, timeout: float = 2.0) -> dict[str, Any]:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        msg = recv(ws, max(0.01, end - time.monotonic()))
        if msg["type"] == kind:
            return msg
    raise AssertionError(f"no {kind} message")


def closed_code(ws: ClientConnection, timeout: float = 3.0) -> int | None:
    try:
        while True:
            ws.recv(timeout)
    except ConnectionClosed as exc:
        return exc.rcvd.code if exc.rcvd is not None else None
    except TimeoutError:
        return None


@pytest.fixture()
def make_bridge(tmp_path: Path) -> Iterator[Callable[..., Harness]]:
    started: list[Bridge] = []
    harnesses: list[Harness] = []

    def factory(
        auth_timeout_s: float = 1.0, on_command: Callable[[BridgeCommand], None] | None = None
    ) -> Harness:
        commands: list[BridgeCommand] = []
        audit = AuditLog(tmp_path / f"audit{len(started)}.log")
        settings = BridgeSettings(
            "127.0.0.1", 0, (ORIGIN,), auth_timeout_s, tmp_path / f"bridge{len(started)}.token"
        )
        bridge = Bridge(settings, on_command or commands.append, audit)
        bridge.start()
        started.append(bridge)
        harnesses.append(Harness(bridge, commands, audit))
        return harnesses[-1]

    yield factory
    for harness in harnesses:
        for ws in harness.clients:
            ws.close()
    for bridge in started:
        bridge.stop()


@pytest.fixture()
def h(make_bridge: Callable[..., Harness]) -> Harness:
    return make_bridge()


# ----------------------------------------------------------------- binding / host
@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.10", "::", "gestra.example.com"])
def test_refuses_to_bind_non_loopback(host: str, tmp_path: Path) -> None:
    bridge = Bridge(BridgeSettings(host, 0, (ORIGIN,), 1.0, tmp_path / "t"), lambda c: None)
    with pytest.raises(BridgeError):
        bridge.start()
    with pytest.raises(BridgeError):
        loopback_socket(host, 0)
    assert not (tmp_path / "t").exists()


def test_listens_on_loopback_only(h: Harness) -> None:
    sock = loopback_socket("localhost", 0)
    try:
        assert sock.getsockname()[0] == "127.0.0.1"
    finally:
        sock.close()
    assert h.bridge.running and h.bridge.port > 0


def test_port_in_use_is_reported_not_crashing(h: Harness, tmp_path: Path) -> None:
    other = Bridge(
        BridgeSettings("127.0.0.1", h.bridge.port, (ORIGIN,), 1.0, tmp_path / "x"),
        lambda c: None,
    )
    with pytest.raises(BridgeError):
        other.start()
    assert not (tmp_path / "x").exists()
    assert h.bridge.running  # the first bridge is unaffected


# --------------------------------------------------------------------- handshake
@pytest.mark.parametrize("origin", ["https://evil.example", "http://localhost:3000", "null", None])
def test_rejects_foreign_or_missing_origin(h: Harness, origin: str | None) -> None:
    with pytest.raises(InvalidStatus) as exc:
        h.connect(origin=origin)
    assert exc.value.response.status_code == 403
    assert any(e["event"] == "bridge_ditolak" for e in h.audit.entries())


def _raw_handshake(port: int, host_header: str, origin: str = ORIGIN) -> str:
    request = (
        "GET / HTTP/1.1\r\n"
        f"Host: {host_header}\r\n"
        "Upgrade: websocket\r\nConnection: Upgrade\r\n"
        "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n"
        f"Origin: {origin}\r\n\r\n"
    )
    with socket.create_connection(("127.0.0.1", port), timeout=2) as s:
        s.sendall(request.encode())
        return s.recv(1024).decode(errors="replace").split("\r\n", 1)[0]


def test_rejects_dns_rebinding_host_header(h: Harness) -> None:
    port = h.bridge.port
    assert " 403 " in _raw_handshake(port, f"evil.example:{port}")
    assert " 403 " in _raw_handshake(port, "127.0.0.1:1")  # wrong port
    assert " 101 " in _raw_handshake(port, f"localhost:{port}")


class _FakeConnection:
    def __init__(self, peer: str) -> None:
        self.remote_address = (peer, 50000)
        self.responses: list[int] = []

    def respond(self, status: int, text: str) -> str:
        self.responses.append(int(status))
        return "rejected"


@pytest.mark.parametrize("peer", ["192.168.1.5", "10.0.0.2", "::ffff:192.168.1.5", "fe80::1"])
def test_rejects_non_loopback_peer(h: Harness, peer: str) -> None:
    conn = _FakeConnection(peer)
    req = Request("/", Headers(Host=f"127.0.0.1:{h.bridge.port}", Origin=ORIGIN))
    assert h.bridge._check_handshake(conn, req) == "rejected"  # type: ignore[arg-type]
    assert conn.responses == [403]


@pytest.mark.parametrize("peer", ["127.0.0.1", "::1", "::ffff:127.0.0.1"])
def test_accepts_loopback_peer(h: Harness, peer: str) -> None:
    req = Request("/", Headers(Host=f"127.0.0.1:{h.bridge.port}", Origin=ORIGIN))
    assert h.bridge._check_handshake(_FakeConnection(peer), req) is None  # type: ignore[arg-type]


def test_limits_number_of_clients(h: Harness) -> None:
    clients = [h.login() for _ in range(MAX_CLIENTS)]
    with pytest.raises(InvalidStatus) as exc:
        h.connect()
    assert exc.value.response.status_code == 503
    for ws in clients:
        ws.close()


# ---------------------------------------------------------------------- token
def test_token_file_is_private_random_and_removed_on_stop(make_bridge) -> None:
    a, b = make_bridge(), make_bridge()
    path = a.bridge.settings.token_path
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert len(a.token) >= 32 and a.token != b.token
    assert a.token not in repr(a.bridge)
    a.bridge.stop()
    assert not path.exists()


def test_valid_token_gets_hello_and_pong(h: Harness) -> None:
    with h.login() as ws:
        send(ws, "ping", id="p1")
        pong = recv(ws)
        assert (pong["v"], pong["type"], pong["id"]) == (1, "pong", "p1")
        assert h.bridge.client_count == 1


@pytest.mark.parametrize(
    "first",
    [
        {"type": "auth", "data": {"token": "salah"}},
        {"type": "ping", "data": {}},  # anything before auth
        {"type": "gate.respond", "data": {"id": 1, "approved": True}},
        {"type": "auth", "data": {"token": "x", "confirmed": True}},
    ],
)
def test_wrong_or_missing_auth_closes_connection(h: Harness, first: dict[str, Any]) -> None:
    ws = h.connect()
    ws.send(json.dumps({"v": 1, "id": "a", **first}))
    assert closed_code(ws) == CLOSE_AUTH_FAILED
    assert h.commands == [] and h.bridge.client_count == 0


def test_binary_first_message_closes_connection(h: Harness) -> None:
    ws = h.connect()
    ws.send(b"\x00\x01")
    assert closed_code(ws) == CLOSE_AUTH_FAILED


def test_auth_timeout_closes_connection(make_bridge) -> None:
    h = make_bridge(auth_timeout_s=0.2)
    ws = h.connect()
    start = time.monotonic()
    assert closed_code(ws) == CLOSE_AUTH_FAILED
    assert time.monotonic() - start < 2.0


def test_token_never_written_to_audit_log(h: Harness) -> None:
    with h.login() as ws:
        send(ws, "auth", {"token": h.token})  # second auth is refused, not echoed
        assert recv(ws)["type"] == "error"
    bad = h.connect()
    send(bad, "auth", {"token": h.token + "x"})
    closed_code(bad)
    text = h.audit.path.read_text(encoding="utf-8")
    assert h.token not in text


# ---------------------------------------------------------------- after auth
def test_valid_command_reaches_handler_and_is_acked(h: Harness) -> None:
    with h.login() as ws:
        send(ws, "macro.run", {"name": "mode_kerja"}, id="k1")
        ack = recv(ws)
        assert ack["type"] == "ack" and ack["data"] == {"ref": "k1"}
    (cmd,) = h.commands
    assert cmd.type is BridgeInbound.MACRO_RUN and cmd.data == {"name": "mode_kerja"}


@pytest.mark.parametrize(
    "kind,data",
    [
        ("gate.respond", {"id": 1, "approved": True, "confirmed": True}),
        ("gate.respond", {"id": 1, "approved": True, "risky": False}),
        ("gate.respond", {"id": "1", "approved": True}),
        ("gate.respond", {"id": True, "approved": True}),
        ("gate.respond", {"id": 1, "approved": "ya"}),
        ("macro.run", {"name": "hapus_semua"}),
        ("macro.run", {"name": "mode_kerja", "steps": [["trash_files", {}]]}),
        ("assistant.text", {"text": ""}),
        ("assistant.text", {"text": "x" * 501}),
        ("run_tool", {"tool": "trash_files"}),
        ("control.pause", {"force": True}),
    ],
)
def test_invalid_commands_are_rejected_before_handler(
    h: Harness, kind: str, data: dict[str, Any]
) -> None:
    with h.login() as ws:
        send(ws, kind, data)
        assert recv(ws)["type"] == "error"
        send(ws, "ping")  # connection stays usable
        assert recv(ws)["type"] == "pong"
    assert h.commands == []


def test_wrong_protocol_version_is_rejected(h: Harness) -> None:
    with h.login() as ws:
        ws.send(json.dumps({"v": 2, "type": "control.pause", "id": "x", "data": {}}))
        assert recv(ws)["type"] == "error"
        ws.send(json.dumps({"v": 1, "type": "control.pause", "data": {}, "extra": 1}))
        assert recv(ws)["type"] == "error"
    assert h.commands == []


def test_oversized_message_closes_connection(h: Harness) -> None:
    ws = h.login()
    send(ws, "assistant.text", {"text": "a" * (70 * 1024)})
    assert closed_code(ws) == 1009  # message too big
    assert h.commands == []


def test_handler_exception_does_not_kill_server(make_bridge) -> None:
    def boom(cmd: BridgeCommand) -> None:
        raise RuntimeError("rusak")

    h = make_bridge(on_command=boom)
    with h.login() as ws:
        send(ws, "control.pause")
        assert recv(ws)["type"] == "error"
    with h.login() as ws:  # still accepting
        send(ws, "ping")
        assert recv(ws)["type"] == "pong"


# ------------------------------------------------------------------ outbound
def test_publish_reaches_only_authenticated_clients(h: Harness) -> None:
    unauth = h.connect()
    with h.login() as ws:
        h.bridge.publish(BridgeMessage(BridgeOutbound.STATUS, {"x": 1}))
        assert recv_until(ws, "status")["data"] == {"x": 1}
    assert closed_code(unauth, timeout=3.0) == CLOSE_AUTH_FAILED  # never got the status


def test_publish_never_blocks_on_slow_client(h: Harness) -> None:
    ws = h.login()  # never reads
    start = time.perf_counter()
    for i in range(5000):
        h.bridge.publish(BridgeMessage(BridgeOutbound.TELEMETRY, {"i": i}))
    assert time.perf_counter() - start < 1.0
    time.sleep(0.2)
    client = next(iter(h.bridge._clients.values()))
    assert client.queue.qsize() <= CLIENT_QUEUE_SIZE
    assert client.dropped > 0  # the oldest messages were dropped, not buffered forever
    received = 0
    with contextlib.suppress(TimeoutError):
        while True:  # the client catches up and only sees a bounded backlog
            ws.recv(0.3)
            received += 1
    assert received < 5000
    ws.close()


def test_publish_rejects_binary_payload(h: Harness) -> None:
    import numpy as np

    from core.protocol import ProtocolError

    with h.login():
        with pytest.raises(ProtocolError):
            h.bridge.publish(BridgeMessage(BridgeOutbound.LANDMARKS, {"frame": np.zeros((2, 2))}))
        with pytest.raises(ProtocolError):
            h.bridge.publish(BridgeMessage(BridgeOutbound.STATUS, {"audio": b"RIFF"}))


def test_offline_mode_bridge_makes_no_outbound_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Listening on loopback is allowed; connecting out or resolving names is not."""
    attempts: list[str] = []
    real_connect = socket.socket.connect

    def guarded_connect(self: socket.socket, address: Any) -> Any:
        if address[0] not in ("127.0.0.1", "::1"):
            attempts.append(str(address))
            raise AssertionError("outbound connection")
        return real_connect(self, address)

    def no_dns(*args: Any, **kwargs: Any) -> Any:
        attempts.append(f"getaddrinfo{args[:1]}")
        raise AssertionError("name resolution")

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "getaddrinfo", no_dns)
    bridge = Bridge(
        BridgeSettings("127.0.0.1", 0, (ORIGIN,), 1.0, tmp_path / "t"),
        lambda c: None,
        AuditLog(tmp_path / "a.log"),
    )
    bridge.start()
    try:
        bridge.publish(BridgeMessage(BridgeOutbound.STATUS, {"offline_mode": True}))
    finally:
        bridge.stop()
    assert attempts == []

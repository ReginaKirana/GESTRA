"""Local WebSocket bridge between GESTRA (Python) and the Tauri UI.

Security layers, in order:
1. Binds only to a loopback address (`GESTRA_WS_HOST`), checked again here.
2. Handshake: rejects non-loopback peers, a `Host` header other than this loopback
   address (DNS rebinding), and an `Origin` outside `GESTRA_BRIDGE_ORIGINS` (so a web
   page in a browser cannot talk to the bridge).
3. Session token: a random token per run, written with mode 0600 to
   `~/Library/Application Support/GESTRA/bridge.token`. The first message must be
   `auth` with that token within `GESTRA_BRIDGE_AUTH_TIMEOUT_MS`, otherwise the
   connection is closed. The token is never logged or audited.
4. Every later message is validated by `core.protocol` (closed schemas).

Threading: the server runs its own asyncio loop on the `gestra-bridge` thread.
`publish()` is thread-safe and never blocks the tracking loop: each client has a small
bounded queue and the oldest message is dropped when a client is slow. Validated UI
requests are handed to `on_command` (the app puts them on the main-thread queue);
the bridge itself never calls the executor.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import ipaddress
import itertools
import logging
import os
import secrets
import socket
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from http import HTTPStatus
from pathlib import Path
from typing import Any

from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response

from core.config import Config
from core.events import (
    BRIDGE_PROTOCOL_VERSION,
    BridgeCommand,
    BridgeInbound,
    BridgeMessage,
    BridgeOutbound,
)
from core.protocol import (
    MAX_MESSAGE_BYTES,
    ProtocolError,
    decode_inbound,
    encode_outbound,
    gate_payload,
    landmarks_payload,
    status_payload,
    telemetry_payload,
)
from executor.audit import AuditLog

log = logging.getLogger(__name__)

DEFAULT_TOKEN_PATH = Path.home() / "Library" / "Application Support" / "GESTRA" / "bridge.token"
MAX_CLIENTS = 4
CLIENT_QUEUE_SIZE = 32
CLOSE_AUTH_FAILED = 4401
CLOSE_PROTOCOL = 4400
_START_TIMEOUT_S = 5.0


class BridgeError(RuntimeError):
    """The bridge could not start (e.g. non-loopback host or port already in use)."""


def is_loopback_host(host: str) -> bool:
    """True for `localhost` and loopback IPs (incl. IPv4-mapped IPv6)."""
    if host.lower() == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return False
    mapped = getattr(ip, "ipv4_mapped", None)
    return bool(ip.is_loopback or (mapped is not None and mapped.is_loopback))


def loopback_socket(host: str, port: int) -> socket.socket:
    """A listening-ready TCP socket bound to a loopback IP (no name resolution)."""
    if not is_loopback_host(host):
        raise BridgeError(f"Bridge hanya boleh di alamat lokal, bukan {host!r}")
    ip = "127.0.0.1" if host.lower() == "localhost" else host.strip("[]")
    family = socket.AF_INET6 if ":" in ip else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((ip, port))
        sock.setblocking(False)
    except OSError:
        sock.close()
        raise
    return sock


@dataclass(frozen=True, slots=True)
class BridgeSettings:
    """Network and auth parameters of the bridge."""

    host: str
    port: int
    origins: tuple[str, ...]
    auth_timeout_s: float
    token_path: Path = DEFAULT_TOKEN_PATH

    @classmethod
    def from_config(cls, cfg: Config, token_path: Path | None = None) -> BridgeSettings:
        """Settings from `.env` (`GESTRA_WS_*`, `GESTRA_BRIDGE_*`)."""
        return cls(
            cfg.ws_host,
            cfg.ws_port,
            cfg.bridge_origins,
            cfg.bridge_auth_timeout_ms / 1000.0,
            token_path or DEFAULT_TOKEN_PATH,
        )


@dataclass(eq=False)
class _Client:
    id: int
    connection: ServerConnection
    queue: asyncio.Queue[str] = field(default_factory=lambda: asyncio.Queue(CLIENT_QUEUE_SIZE))
    dropped: int = 0


def write_token(path: Path, token: str) -> None:
    """Write the session token readable by the current user only (0600)."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_name(path.name + ".tmp")
    with contextlib.suppress(FileNotFoundError):
        tmp.unlink()
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(token)
    os.replace(tmp, path)


class Bridge:
    """Loopback-only, token-authenticated WebSocket server for the UI."""

    def __init__(
        self,
        settings: BridgeSettings,
        on_command: Callable[[BridgeCommand], None],
        audit: AuditLog | None = None,
        token: str | None = None,
    ) -> None:
        self.settings = settings
        self._on_command = on_command
        self._audit = audit
        self._token = token or secrets.token_urlsafe(32)
        self._ids = itertools.count(1)
        self._clients: dict[int, _Client] = {}
        self._pending_handshakes = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop: asyncio.Event | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._port = 0

    def __repr__(self) -> str:  # never show the token
        return f"Bridge(host={self.settings.host!r}, port={self._port or self.settings.port})"

    # ------------------------------------------------------------ lifecycle
    @property
    def port(self) -> int:
        """Bound TCP port (useful when started with port 0 in tests)."""
        return self._port

    @property
    def running(self) -> bool:
        """True while the server thread is alive and listening."""
        return self._thread is not None and self._thread.is_alive() and self._ready.is_set()

    @property
    def client_count(self) -> int:
        """Number of authenticated clients."""
        return len(self._clients)

    def start(self) -> None:
        """Start listening; raises `BridgeError` if the host is not loopback or bind fails."""
        if not is_loopback_host(self.settings.host):
            raise BridgeError(f"Bridge hanya boleh di alamat lokal, bukan {self.settings.host!r}")
        if self._thread is not None:
            return
        try:
            write_token(self.settings.token_path, self._token)
        except OSError as exc:
            raise BridgeError(f"Token sesi bridge tidak bisa ditulis: {exc}") from exc
        self._thread = threading.Thread(target=self._run, name="gestra-bridge", daemon=True)
        self._thread.start()
        if not self._ready.wait(_START_TIMEOUT_S) or self._error is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
            self._remove_token_file()
            raise BridgeError(f"Bridge gagal dimulai: {self._error}") from self._error
        self._record("bridge_mulai", host=self.settings.host, port=self._port)
        log.info("Bridge UI aktif di ws://%s:%d", self.settings.host, self._port)

    def stop(self) -> None:
        """Close all connections, stop the loop, and remove the token file."""
        thread, loop, stop = self._thread, self._loop, self._stop
        if thread is None:
            return
        if loop is not None and stop is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(stop.set)
        thread.join(timeout=3.0)
        self._thread = None
        self._ready.clear()
        self._remove_token_file()
        self._record("bridge_berhenti")

    def _remove_token_file(self) -> None:
        path = self.settings.token_path
        try:
            if path.read_text(encoding="utf-8") == self._token:
                path.unlink()
        except OSError:
            pass

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        try:
            loop.run_until_complete(self._serve())
        except BaseException as exc:  # noqa: BLE001 - reported to start()
            self._error = exc
            self._ready.set()
        finally:
            loop.close()

    async def _serve(self) -> None:
        self._stop = asyncio.Event()
        sock = loopback_socket(self.settings.host, self.settings.port)
        async with serve(
            self._handle,
            sock=sock,
            process_request=self._check_handshake,
            max_size=MAX_MESSAGE_BYTES,
            max_queue=16,
            compression=None,
            server_header=None,
            ping_interval=20,
            ping_timeout=20,
        ) as server:
            self._port = _bound_port(server)
            self._ready.set()
            await self._stop.wait()
            for client in list(self._clients.values()):
                await client.connection.close(1001, "GESTRA berhenti")

    # -------------------------------------------------------------- outbound
    def publish(self, msg: BridgeMessage) -> None:
        """Send to every authenticated client (thread-safe, non-blocking)."""
        if not self._clients:
            return
        self._schedule(None, encode_outbound(msg))

    def send_to(self, client_id: int, msg: BridgeMessage) -> None:
        """Send to one client (thread-safe, non-blocking); ignored if it disconnected."""
        if client_id in self._clients:
            self._schedule(client_id, encode_outbound(msg))

    def _schedule(self, client_id: int | None, text: str) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        with contextlib.suppress(RuntimeError):  # loop closing during shutdown
            loop.call_soon_threadsafe(self._enqueue_all, client_id, text)

    def _enqueue_all(self, client_id: int | None, text: str) -> None:
        targets = self._clients.values() if client_id is None else [self._clients.get(client_id)]
        for client in targets:
            if client is not None:
                _enqueue(client, text)

    # ------------------------------------------------------------- handshake
    def _allowed_hosts(self) -> set[str]:
        port = self._port
        return {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}

    def _check_handshake(self, connection: ServerConnection, request: Request) -> Response | None:
        peer = _peer_host(connection)
        headers: Headers = request.headers
        origin = headers.get("Origin")
        host = (headers.get("Host") or "").lower()
        reason = ""
        if not is_loopback_host(peer):
            reason = "alamat bukan lokal"
        elif host not in self._allowed_hosts():
            reason = "header Host tidak lokal"
        elif origin is None or origin not in self.settings.origins:
            reason = "origin tidak diizinkan"
        elif len(self._clients) + self._pending_handshakes >= MAX_CLIENTS:
            reason = "terlalu banyak klien"
        if reason:
            self._record("bridge_ditolak", reason=reason, peer=peer, origin=origin or "")
            log.warning("Koneksi bridge ditolak (%s) dari %s, origin %r", reason, peer, origin)
            status = (
                HTTPStatus.SERVICE_UNAVAILABLE
                if reason == "terlalu banyak klien"
                else HTTPStatus.FORBIDDEN
            )
            return connection.respond(status, "Ditolak.\n")
        return None

    # ------------------------------------------------------------ connection
    async def _handle(self, connection: ServerConnection) -> None:
        self._pending_handshakes += 1
        try:
            authed = await self._authenticate(connection)
        finally:
            self._pending_handshakes -= 1
        if not authed:
            return
        client = _Client(next(self._ids), connection)
        self._clients[client.id] = client
        sender = asyncio.create_task(self._sender(client))
        origin = connection.request.headers.get("Origin", "") if connection.request else ""
        self._record("bridge_terhubung", client=client.id, origin=origin)
        _enqueue(
            client,
            encode_outbound(
                BridgeMessage(
                    BridgeOutbound.HELLO,
                    {"protocol": BRIDGE_PROTOCOL_VERSION, "client_id": client.id},
                )
            ),
        )
        try:
            async for raw in connection:
                self._receive(client, raw)
        except ConnectionClosed:
            pass
        finally:
            self._clients.pop(client.id, None)
            sender.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await sender
            self._record("bridge_putus", client=client.id, dropped=client.dropped)

    async def _authenticate(self, connection: ServerConnection) -> bool:
        peer = _peer_host(connection)
        try:
            raw = await asyncio.wait_for(connection.recv(), self.settings.auth_timeout_s)
            msg = decode_inbound(raw)
            if msg.type != BridgeInbound.AUTH:
                raise ProtocolError("pesan pertama harus auth")
            if not hmac.compare_digest(str(msg.data["token"]), self._token):
                raise ProtocolError("token salah")
        except TimeoutError:
            reason = "auth timeout"
        except ConnectionClosed:
            return False
        except ProtocolError as exc:
            reason = str(exc)
        else:
            return True
        self._record("bridge_ditolak", reason=f"auth: {reason}", peer=peer)
        log.warning("Autentikasi bridge gagal (%s) dari %s", reason, peer)
        await connection.close(CLOSE_AUTH_FAILED, "autentikasi gagal")
        return False

    def _receive(self, client: _Client, raw: str | bytes) -> None:
        try:
            msg = decode_inbound(raw)
        except ProtocolError as exc:
            _enqueue(client, _error_text("", str(exc)))
            return
        kind = BridgeInbound(msg.type)
        if kind is BridgeInbound.PING:
            _enqueue(client, encode_outbound(BridgeMessage(BridgeOutbound.PONG, {}, msg.id)))
            return
        if kind is BridgeInbound.AUTH:
            _enqueue(client, _error_text(msg.id, "sudah terautentikasi"))
            return
        command = BridgeCommand(kind, dict(msg.data), client.id, msg.id)
        try:
            self._on_command(command)
        except Exception as exc:  # noqa: BLE001 - never let a handler kill the server
            log.exception("Handler perintah bridge gagal")
            _enqueue(client, _error_text(msg.id, f"gagal diproses: {exc}"))
            return
        self._record("bridge_perintah", client=client.id, type=kind.value)
        _enqueue(client, encode_outbound(BridgeMessage(BridgeOutbound.ACK, {"ref": msg.id})))

    async def _sender(self, client: _Client) -> None:
        try:
            while True:
                text = await client.queue.get()
                await client.connection.send(text)
        except ConnectionClosed:
            pass

    def _record(self, event: str, **fields: Any) -> None:
        if self._audit is not None:
            self._audit.record(event, **fields)


def _enqueue(client: _Client, text: str) -> None:
    """Put without blocking; a slow client loses its oldest message instead."""
    if client.queue.full():
        with contextlib.suppress(asyncio.QueueEmpty):
            client.queue.get_nowait()
            client.dropped += 1
    client.queue.put_nowait(text)


def _error_text(ref: str, message: str) -> str:
    return encode_outbound(BridgeMessage(BridgeOutbound.ERROR, {"ref": ref, "message": message}))


def _peer_host(connection: ServerConnection) -> str:
    address = connection.remote_address
    return str(address[0]) if address else ""


def _bound_port(server: Server) -> int:
    for sock in server.sockets:
        return int(sock.getsockname()[1])
    return 0


class BridgePublisher:
    """Throttles what the main loop sends: status + telemetry at `telemetry_hz`,
    landmarks at `landmarks_hz` (0 = off), and gate edges immediately."""

    def __init__(
        self,
        bridge: Bridge,
        *,
        telemetry_hz: float,
        landmarks_hz: float,
        face_stride: int,
        offline_mode: bool,
        send_audio: bool,
    ) -> None:
        self.bridge = bridge
        self._telemetry_period = 1.0 / telemetry_hz
        self._landmarks_period = 1.0 / landmarks_hz if landmarks_hz > 0 else None
        self.face_stride = face_stride
        self.offline_mode = offline_mode
        self.send_audio = send_audio
        self._next_status = 0.0
        self._next_landmarks = 0.0
        self._gate_id: int | None = None

    def update(
        self,
        now_s: float,
        controller: Any,
        assistant: Any,
        telemetry: Callable[[], Any],
        face: Any = None,
        hand: Any = None,
    ) -> None:
        """Call once per frame from the main loop (cheap when nothing is due)."""
        self._gate_edges(assistant)
        if self.bridge.client_count == 0:
            return
        if now_s >= self._next_status:
            self._next_status = now_s + self._telemetry_period
            self.bridge.publish(
                BridgeMessage(
                    BridgeOutbound.STATUS,
                    status_payload(
                        controller,
                        assistant,
                        offline_mode=self.offline_mode,
                        send_audio=self.send_audio,
                    ),
                )
            )
            self.bridge.publish(
                BridgeMessage(BridgeOutbound.TELEMETRY, telemetry_payload(telemetry()))
            )
        if (
            self._landmarks_period is not None
            and face is not None
            and hand is not None
            and now_s >= self._next_landmarks
        ):
            self._next_landmarks = now_s + self._landmarks_period
            self.bridge.publish(
                BridgeMessage(
                    BridgeOutbound.LANDMARKS, landmarks_payload(face, hand, self.face_stride)
                )
            )

    def _gate_edges(self, assistant: Any) -> None:
        pending = assistant.pending
        current = int(pending.id) if pending is not None else None
        if current == self._gate_id:
            return
        if self._gate_id is not None:
            self.bridge.publish(BridgeMessage(BridgeOutbound.GATE_RESOLVED, {"id": self._gate_id}))
        if pending is not None:
            self.bridge.publish(
                BridgeMessage(
                    BridgeOutbound.GATE_PENDING,
                    gate_payload(pending, assistant.pending_remaining_s),
                )
            )
        self._gate_id = current

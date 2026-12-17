"""Block every network connection that does not go to this machine.

Tests must never reach a real LLM, Gmail or DNS. install() patches
socket.socket.connect / connect_ex and socket.getaddrinfo so that only
loopback addresses, 'localhost' and Unix sockets get through. Anything else
raises NetworkBlockedError (a ConnectionRefusedError, so client libraries
treat it as a refused connection).
"""

import ipaddress
import socket
from typing import Any

import pytest

LOCAL_NAMES = {"localhost", "localhost.localdomain", ""}


class NetworkBlockedError(ConnectionRefusedError):
    """A test tried to open a connection to a non-localhost address."""


def is_local_host(host: object) -> bool:
    if host is None:
        return True
    if isinstance(host, bytes):
        host = host.decode()
    host = str(host).split("%", 1)[0]  # drop an IPv6 zone id
    if host.lower() in LOCAL_NAMES:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _check(sock: socket.socket, address: Any) -> None:
    if getattr(socket, "AF_UNIX", None) is not None and sock.family == socket.AF_UNIX:
        return
    host = address[0] if isinstance(address, tuple) else address
    if not is_local_host(host):
        raise NetworkBlockedError(
            f"test harness blocked a network connection to {address!r}: "
            "tests may only connect to localhost (see tests/helpers/network_guard.py)"
        )


def install(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch the socket module for the duration of one test."""
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    real_getaddrinfo = socket.getaddrinfo

    def connect(self: socket.socket, address: Any) -> None:
        _check(self, address)
        return real_connect(self, address)

    def connect_ex(self: socket.socket, address: Any) -> int:
        try:
            _check(self, address)
        except NetworkBlockedError as e:
            return e.errno or 111  # ECONNREFUSED on Linux; nonzero is what matters
        return real_connect_ex(self, address)

    def getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        if not is_local_host(host):
            raise NetworkBlockedError(
                f"test harness blocked a DNS lookup of {host!r}: tests may only use localhost"
            )
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)

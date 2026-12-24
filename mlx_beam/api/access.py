"""Who may talk to the server: a key outside loopback unless the operator
says otherwise, and a Host the server was told about - both decided at
start, both reported in /health.api.auth."""

from __future__ import annotations

import hmac
import ipaddress
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from urllib.parse import urlsplit

# Names and addresses that mean this machine; a bind on one of them is
# reachable only from processes on it, so no key is asked for.
LOOPBACK_NAMES = ("localhost", "127.0.0.1", "::1")

# A Host header's value: a name or an address, an IPv6 one in brackets, and
# the port. A name outside ASCII arrives in its xn-- form.
_HOST_HEADER = re.compile(r"([a-z0-9._-]+|\[[0-9a-f:.]+\])(:[0-9]+)?")
# What a browser leaves out of an Origin.
_DEFAULT_PORTS = {"http": 80, "https": 443}


class AccessError(ValueError):
    """The flags do not add up to a policy the server can start with."""


def is_loopback(host: str) -> bool:
    name = host.strip().strip("[]").lower()
    if name == "localhost":
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


def _hostname(value: str) -> str:
    """The Host header without its port, lowercased: `name:8000`,
    `[::1]:8000`, `::1`."""
    value = value.strip().lower()
    if value.startswith("["):
        value = value[1:].split("]", 1)[0]
    elif value.count(":") == 1:
        return value.split(":", 1)[0]
    address, _, zone = value.partition("%")
    # A client leaves out the zone of an address, as in `fe80::1%en0`: it names
    # an interface of one machine. Behind anything else a `%` is no zone.
    return address if zone and _is_ipv6(address) else value


def _is_ipv6(value: str) -> bool:
    try:
        ipaddress.IPv6Address(value)
    except ValueError:
        return False
    return True


def _allowed_host(entry: str) -> str:
    """An entry of --allowed-hosts as `host_allowed` compares it. AccessError
    for one that no Host header can equal."""
    value = entry.strip().lower()
    try:
        ipaddress.ip_address(value)
    except ValueError:
        if not _HOST_HEADER.fullmatch(value):
            raise AccessError(
                f"--allowed-hosts {entry!r}: no Host header has this value; give "
                "each name or address by itself, as in studio.local or "
                "192.168.1.10, without http://, a path or a wildcard"
            ) from None
    return _hostname(value)


def _check_key(key: str) -> None:
    """AccessError for a key that no request can carry in a header. The key
    itself stays out of the message, which goes to the log."""
    if not key.strip():
        problem = "is empty"
    elif key[0].isspace() or "\r" in key or "\n" in key:
        problem = "begins with white space or holds a line break"
    elif any(ord(c) > 0xFF for c in key):
        problem = "holds a character outside Latin-1"
    else:
        return
    raise AccessError(
        f"--api-key {problem}, so no request could carry it; give another key, or "
        "leave the flag out to serve without one"
    )


@dataclass(frozen=True)
class Access:
    # "loopback": the bind is local, nothing asked; "key": a bearer or
    # x-api-key must match; "skipped": open on purpose, by the flag.
    mode: str
    key: str | None
    hosts: tuple[str, ...]

    @classmethod
    def resolve(
        cls,
        host: str,
        api_key: str | None = None,
        skip_api_key: bool = False,
        allowed_hosts: Iterable[str] = (),
    ) -> Access:
        """The policy for a bind: a key or the explicit skip is required
        off loopback, refused with both options named."""
        if api_key is not None:
            _check_key(api_key)
            if skip_api_key:
                raise AccessError("--api-key and --skip-api-key exclude each other")
            mode = "key"
        elif skip_api_key:
            mode = "skipped"
        elif is_loopback(host):
            mode = "loopback"
        else:
            raise AccessError(
                f"--host {host} is reachable from other machines: pass --api-key "
                "<key> to require a key, or --skip-api-key to serve without one"
            )
        hosts = {_hostname(n) for n in LOOPBACK_NAMES}
        hosts.add(_hostname(host))
        hosts.update(_allowed_host(n) for n in allowed_hosts)
        return cls(mode, api_key, tuple(sorted(hosts)))

    @classmethod
    def local(cls) -> Access:
        return cls.resolve("127.0.0.1")

    @property
    def wildcard(self) -> bool:
        """A bind on every interface: the Host clients send is not the
        bind address, so a name must be on the list."""
        return any(h in ("0.0.0.0", "::") for h in self.hosts)

    def host_allowed(self, header: str | None) -> bool:
        # No Host at all is HTTP/1.0; a browser always sends one, and the
        # rebinding attack needs the browser, so the bare request passes.
        if not header:
            return True
        return _hostname(header) in self.hosts

    def authorized(self, headers: Mapping[str, str]) -> bool:
        if self.mode != "key":
            return True
        offered = headers.get("x-api-key") or ""
        auth = headers.get("Authorization") or ""
        if not offered and auth[:7].lower() == "bearer ":
            offered = auth[7:].strip()
        # Compared as bytes: the header may carry any Latin-1 character
        # (http.server decodes it so), and compare_digest takes str only
        # in ASCII - a wrong key is a 401, not a dropped connection.
        return bool(offered) and hmac.compare_digest(
            offered.encode("utf-8"), (self.key or "").encode("utf-8")
        )

    def describe(self) -> dict:
        return {"mode": self.mode, "allowed_hosts": list(self.hosts)}


def _as_sent(origin: str) -> str | None:
    """The origin as a browser sends it for a page there, or None where no
    browser sends one like it."""
    if "://" not in origin or "*" in origin or not origin.isascii():
        return None
    try:
        parts = urlsplit(origin)
        port = parts.port
    except ValueError:
        return None
    if parts.scheme not in _DEFAULT_PORTS:
        # An extension's or an app's own scheme; `file://` has no host.
        return f"{parts.scheme}://{parts.netloc}" if parts.scheme else None
    if not parts.hostname:
        return None
    host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
    shown = "" if port in (None, _DEFAULT_PORTS[parts.scheme]) else f":{port}"
    return f"{parts.scheme}://{host}{shown}"


def check_allowed_origins(origins: Sequence[str]) -> tuple[str, ...]:
    """The origin list as the server keeps it; an entry no browser sends or
    `null` is refused - by `serve` before the model loads, by `Served` when
    it is built."""
    for origin in origins:
        if not origin:
            raise ValueError(
                "--allowed-origins: an entry must not be empty; leave the flag out "
                "to admit no page"
            )
        # An origin goes back out as a header value: CR or LF would write
        # into the response, and no browser sends an Origin with whitespace.
        if any(c.isspace() for c in origin):
            raise ValueError(
                f"--allowed-origins {origin!r}: an origin must not contain whitespace"
            )
        if origin == "null":
            raise ValueError(
                "--allowed-origins null would admit every sandboxed page and "
                "local file; serve the page over http and list that origin"
            )
        if origin == "*":
            continue
        sent = _as_sent(origin)
        if sent is None:
            raise ValueError(
                f"--allowed-origins {origin}: no browser sends this as an origin; "
                "list each one as scheme://host[:port], as in https://app.example "
                "(a name outside ASCII in its xn-- form), or * alone for every page"
            )
        if sent != origin:
            raise ValueError(
                f"--allowed-origins {origin}: a browser sends this origin as "
                f"{sent}, so this entry would never match; list {sent}"
            )
    return tuple(origins)

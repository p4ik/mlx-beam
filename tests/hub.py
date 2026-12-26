"""A Hub on this machine that the real client library talks to: a repository is
a folder per commit, and what was asked for is kept."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from socketserver import ThreadingTCPServer
from urllib.parse import unquote, urlsplit

from huggingface_hub import constants

FIRST, SECOND = "1" * 40, "2" * 40


class Hub:
    def __init__(self, root: Path):
        self.root = root
        self.head = FIRST
        # Where the branch stands once its config.json was sent.
        self.moves_to: str | None = None
        # The paths of the files that were sent, in order.
        self.sent: list[str] = []
        self.requests = 0
        self.unknown: set[str] = set()
        # What the next questions about a file are answered with instead.
        self.errors: list[int] = []
        # How many of the next connections break off, and how long the first
        # answer behind them takes.
        self.breaks = 0
        self.slow_s = 0.0
        # Files the Hub lists and does not give.
        self.refused: set[str] = set()
        # Whether it says what it has and gives no answer about a file.
        self.is_silent = False
        # The error it answers each question about a repository with, and how many
        # questions about a branch it answers before that.
        self.status: int | None = None
        self.answers = 0
        # How long it holds each question before it breaks off without an answer.
        self.holds_s = 0.0

    def put(self, name: str, content: bytes | str | dict, commit: str = FIRST) -> None:
        file = self.root / commit / name
        file.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, dict):
            content = json.dumps(content)
        file.write_bytes(content.encode() if isinstance(content, str) else content)

    def files(self, commit: str) -> dict[str, bytes]:
        folder = self.root / commit
        return {
            f.relative_to(folder).as_posix(): f.read_bytes()
            for f in sorted(folder.rglob("*"))
            if f.is_file()
        }


def _handler(hub: Hub) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def _answer(self, status: int, body: bytes = b"", **headers: str) -> None:
            self.send_response(status)
            for name, value in headers.items():
                # The commit comes from the path of the request.
                value = value.replace("\r", "").replace("\n", "")
                self.send_header(name.replace("_", "-"), value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def do_GET(self) -> None:
            hub.requests += 1
            if hub.holds_s:
                time.sleep(hub.holds_s)
                self.close_connection = True
                return None
            if hub.breaks:
                hub.breaks -= 1
                self.close_connection = True
                return None
            wait, hub.slow_s = hub.slow_s, 0.0
            time.sleep(wait)
            path = unquote(urlsplit(self.path).path).strip("/").split("/")
            if path[:2] == ["api", "models"]:
                return self._describe(path[2:])
            return self._file(path)

        do_HEAD = do_GET

        def _describe(self, path: list[str]) -> None:
            # org/name, then `revision/<rev>` or `tree/<commit>`
            repo, what, revision = "/".join(path[:2]), path[2], path[3]
            if repo in hub.unknown:
                return self._answer(404, X_Error_Code="RepoNotFound")
            if hub.status:
                if what != "revision" or not hub.answers:
                    return self._answer(hub.status)
                hub.answers -= 1
            commit = hub.head if revision == "main" else revision
            files = hub.files(commit)
            if what == "revision":
                answer = {"id": repo, "modelId": repo, "sha": commit, "siblings": []}
            else:
                answer = [
                    {
                        "type": "file",
                        "path": name,
                        "size": len(content),
                        "oid": hashlib.sha1(content).hexdigest(),
                    }
                    for name, content in files.items()
                ]
            return self._answer(
                200, json.dumps(answer).encode(), Content_Type="application/json"
            )

        def _file(self, path: list[str]) -> None:
            # org/name/resolve/<commit>/<file>
            if "/".join(path[:2]) in hub.unknown:
                return self._answer(404, X_Error_Code="RepoNotFound")
            if hub.is_silent:
                self.close_connection = True
                return None
            if self.command == "HEAD" and hub.errors:
                return self._answer(hub.errors.pop(0))
            commit, name = path[3], "/".join(path[4:])
            if name in hub.refused:
                return self._answer(403)
            content = hub.files(commit).get(name)
            if content is None:
                return self._answer(404, X_Error_Code="EntryNotFound")
            if self.command == "GET":
                hub.sent.append(name)
                if name == "config.json" and hub.moves_to:
                    hub.head = hub.moves_to
            etag = f'"{hashlib.sha1(content).hexdigest()}"'
            return self._answer(200, content, ETag=etag, X_Repo_Commit=commit)

    return Handler


@contextmanager
def serving(hub: Hub, monkeypatch, cache: Path):
    """The library's Hub is this one, its cache is `cache`."""
    # Not ThreadingHTTPServer, which looks up the name of the address.
    server = ThreadingTCPServer(("127.0.0.1", 0), _handler(hub))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    endpoint = f"http://127.0.0.1:{server.server_address[1]}"
    monkeypatch.setattr(constants, "ENDPOINT", endpoint)
    monkeypatch.setattr(
        constants,
        "HUGGINGFACE_CO_URL_TEMPLATE",
        endpoint + "/{repo_id}/resolve/{revision}/{filename}",
    )
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    try:
        yield hub
    finally:
        server.shutdown()
        server.server_close()

"""Keys read from a file that is re-checked while the server runs.

Why this exists
---------------
`PLN_API_KEY(S)` and `PLN_OPERATOR_KEY(S)` are read once, at import. Revoking a
leaked key therefore needed a restart, which the 2026-11 HTTP security review
listed as finding 8 (LOW). `PLN_API_KEYS_FILE` / `PLN_OPERATOR_KEYS_FILE` name a
file whose keys are ADDED to the environment's keys and can be withdrawn by
editing the file: the file is stat-ed at most once every
`PLN_KEYS_FILE_RELOAD_SECONDS` (default 5) seconds. It is re-read whole at each
check rather than only when its mtime moves: the file is a few lines, and an
mtime with one-second granularity would miss a same-length edit made within the
second of the previous one, which is exactly what replacing a revoked key is. The environment keys are unchanged and still need a restart to
revoke, so a deployment that wants every key revocable puts them all in the file.

File format: one key per line; blank lines and lines starting with `#` are
ignored; surrounding whitespace is stripped.

Fail closed
-----------
* A configured file makes the corresponding key check REQUIRED, whatever it
  contains. An empty, missing, unreadable or malformed file never turns
  authentication off; it contributes no keys.
* Malformed means: larger than MAX_FILE_BYTES, not UTF-8, or a key line that
  contains whitespace, a comma (the env variable's separator, a sign the
  wrong format was pasted) or a control character. A malformed file is
  rejected WHOLE, not line by line, so a half-edited file cannot leave a key
  valid that the operator meant to remove.
* A file that cannot be read or parsed replaces the previous key set with an
  empty one: a revocation can never be undone by breaking the file.

Keys never reach a log: warnings name the path, the line number and the
reason, never a key.
"""
from __future__ import annotations

import logging
import os
import stat
import threading
import time
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

#: A key file is a handful of lines. Anything larger is a wrong path.
MAX_FILE_BYTES = 64 * 1024


class KeyFileError(ValueError):
    """The file exists but is not a key file; the message never contains a key."""


def parse_key_file(raw: bytes) -> tuple[str, ...]:
    """Keys in `raw`, in order and de-duplicated, or KeyFileError."""
    if len(raw) > MAX_FILE_BYTES:
        raise KeyFileError(f"larger than {MAX_FILE_BYTES} bytes")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise KeyFileError(f"not UTF-8 (byte {exc.start})") from None
    keys: list[str] = []
    for number, line in enumerate(text.splitlines(), 1):
        value = line.strip()
        if not value or value.startswith("#"):
            continue
        if any(ch.isspace() for ch in value):
            raise KeyFileError(f"line {number}: a key contains whitespace")
        if "," in value:
            raise KeyFileError(f"line {number}: a key contains a comma (one key per line)")
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
            raise KeyFileError(f"line {number}: a key contains a control character")
        if value not in keys:
            keys.append(value)
    return tuple(keys)


class ReloadingKeyFile:
    """The keys in one optional file, re-read without a restart.

    `path` None or empty means "not configured": `configured` is False and
    `keys()` is always empty. Thread-safe; `keys()` is cheap between checks.
    """

    def __init__(self, path: Optional[str | os.PathLike], *, reload_seconds: float = 5.0,
                 label: str = "key file") -> None:
        self.path: Optional[Path] = Path(path) if path else None
        self.reload_seconds = max(0.0, float(reload_seconds))
        self.label = label
        self._lock = threading.Lock()
        self._keys: tuple[str, ...] = ()
        self._loaded = False
        self._checked_at: Optional[float] = None
        self._last_problem: Optional[str] = None

    @property
    def configured(self) -> bool:
        return self.path is not None

    def keys(self, *, now: Optional[float] = None) -> tuple[str, ...]:
        if self.path is None:
            return ()
        moment = time.monotonic() if now is None else now
        with self._lock:
            due = (self._checked_at is None
                   or moment - self._checked_at >= self.reload_seconds
                   or moment < self._checked_at)
            if due:
                self._checked_at = moment
                self._refresh()
            return self._keys

    def _refresh(self) -> None:
        """Caller holds the lock."""
        assert self.path is not None
        try:
            if not stat.S_ISREG(os.stat(self.path).st_mode):
                raise KeyFileError("not a regular file")
            with open(self.path, "rb") as fh:
                raw = fh.read(MAX_FILE_BYTES + 1)     # bounded: a wrong path is not slurped
            keys = parse_key_file(raw)
        except OSError as exc:
            self._fail(f"cannot be read ({exc.__class__.__name__})")
            return
        except KeyFileError as exc:
            self._fail(f"is malformed: {exc}")
            return
        changed = keys != self._keys or self._last_problem is not None or not self._loaded
        self._keys, self._last_problem, self._loaded = keys, None, True
        if changed:
            logger.info("%s %s loaded: %d key(s)", self.label, self.path, len(keys))

    def _fail(self, problem: str) -> None:
        self._keys = ()
        if problem != self._last_problem:      # once per change, not once per request
            logger.warning("%s %s %s; none of its keys are accepted until it is fixed",
                           self.label, self.path, problem)
        self._last_problem = problem


_SHARED: dict[tuple[str, str], ReloadingKeyFile] = {}
_SHARED_LOCK = threading.Lock()


def shared_key_file(path: Optional[str], *, reload_seconds: float, label: str) -> ReloadingKeyFile:
    """One reader per (label, path) per process, so the HTTP routes and the
    Gradio button mounted beside them always agree on which keys are valid."""
    with _SHARED_LOCK:
        key = (label, path or "")
        reader = _SHARED.get(key)
        if reader is None:
            reader = _SHARED[key] = ReloadingKeyFile(path, reload_seconds=reload_seconds, label=label)
        return reader

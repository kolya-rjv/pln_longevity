"""Test harness for PeTTa sessions that load a small, explicit knowledge base."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Iterable, Optional, Union

import pytest

REPO = Path(__file__).resolve().parent.parent
PLN_CHAT = REPO / "pln_chat"
if str(PLN_CHAT) not in sys.path:               # conftest does this too; a child process started by a test needs it
    sys.path.insert(0, str(PLN_CHAT))

__all__ = [
    "AtomText", "Kb", "new_kb", "load_text", "runtime_name", "on_petta", "require_runtime",
    "runtime_available", "hyperon_only", "HARNESS_DEADLINE_S",
]

#: A hang must fail a test, not the suite, and a loaded machine (other agents run suites at the same time)
#: must not turn a slow query into a failure: far above the adapter's 60 s default, far below "forever".
HARNESS_DEADLINE_S = float(os.getenv("PLN_TEST_DEADLINE_S", "300"))

#: Historical assertions retained for reference and skipped by conftest.py.
hyperon_only = pytest.mark.hyperon_only

Source = Union[str, "os.PathLike[str]"]


# ── which runtime ─────────────────────────────────────────────────────────────

def runtime_name() -> str:
    return "petta"


def on_petta() -> bool:
    return True


def runtime_available() -> bool:
    """Check for the PeTTa checkout and Janus without importing the engine."""
    from core.metta_runtime import get_runtime
    return get_runtime().available()


def require_runtime(reason: Optional[str] = None) -> str:
    if not runtime_available():
        pytest.skip(reason or "PeTTa is not installed here", allow_module_level=True)
    return runtime_name()


# ── results ───────────────────────────────────────────────────────────────────

class AtomText(str):
    """A result atom as PeTTa returns it: its text, printing as itself.

    `str(atom)` is the text (what every test reads); `repr(atom)` is the text too, as hyperon's
    `Atom.__repr__` is, so `str(result)` of a list of groups prints as hyperon's does.
    """
    __slots__ = ()

    def __repr__(self) -> str:
        return str.__str__(self)


# ── the interpreter ───────────────────────────────────────────────────────────

def _read(source: Source) -> str:
    path = Path(source)
    if not path.is_absolute():
        path = REPO / path
    return path.read_text(encoding="utf-8")


def load_text(files: Iterable[Source]) -> str:
    """The files' text joined with a newline, as the tests always joined it. Relative names are the repo's."""
    return "\n".join(_read(f) for f in files)


class Kb:
    """One PeTTa session holding a loaded knowledge base. Construct with new_kb."""

    runtime = "petta"

    def __init__(self, kb_text: str, deadline_s: Optional[float]) -> None:
        from core.metta_runtime import get_runtime
        self._deadline_s = deadline_s
        self._session = get_runtime("petta").session(kb_text, deadline_s)

    def run(self, text: str, deadline_s: Optional[float] = None) -> list[list[Any]]:
        groups = self._session.run(text, self._deadline_s if deadline_s is None else deadline_s)
        return [[AtomText(s) for s in group] for group in groups]

    @property
    def last_raw(self) -> list[list[str]]:
        """The strings of the last `run` before the adapter normalised them."""
        return self._session.last_raw

    def close(self) -> None:
        self._session.close()

    def __enter__(self) -> "Kb":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


def new_kb(files: Iterable[Source] = (), extra_text: str = "", *, separate: bool = False,
           deadline_s: Optional[float] = None) -> Kb:
    """Load the files and extra text together in a fresh PeTTa session.

    `separate` is accepted for test callers written before PeTTa required a single load.
    """
    texts = [_read(f) for f in files]
    if extra_text:
        texts.append(extra_text)
    return Kb("\n".join(texts), HARNESS_DEADLINE_S if deadline_s is None else deadline_s)

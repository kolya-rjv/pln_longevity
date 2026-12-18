"""PeTTaChainer itself, in a child process, and the truth-value policy `pettachainer` that values routes through it.

Why this exists
---------------
`beta_variance` (core/tv_policy.py) is OUR Python port of the formulas in Roman Treutlein's PeTTaChainer. This module
runs his chainer: the route's links are written as rules in PeTTaChainer's language, the chainer is asked for the
conclusion, and the truth value it returns is the route's. Nothing of the arithmetic is ours. The two can then be
compared on the same recorded routes (docs/pettachainer_spike/IN_RUNTIME.md; item F4 of the action points).

It is optional and never the default. `scripts/setup_pettachainer.sh` installs PeTTaChainer and the PeTTa it needs into
`<repo>/.petta_chainer` at the commits of `scripts/pettachainer.pins`. Without that install, asking for the policy raises
`TvPolicyUnavailable` (a `TvPolicyError`) that says what to run; nothing else in the service is affected.

Two engines, never one process
------------------------------
The service's own engine is PeTTa at `fea8317` (scripts/setup_petta.sh), loaded by janus in a forked child of the service
(core/metta_runtime.py). PeTTaChainer needs PeTTa at `3681b9b`, 25 commits ahead, from another repository, and its own
Python 3.10 environment with its own janus-swi. So the chainer runs in a separate interpreter started with
`subprocess` (core/pettachainer_driver.py, run by the chainer's Python): the two PeTTas share no process, no module
path and no load cache. The parent never imports janus, PeTTa or PeTTaChainer.

The child, as for our own engine
--------------------------------
* It is started on first use and holds PeTTaChainer for the life of one policy object: loading the chainer takes
  about 1.5 s with its load cache and about 17 s the first time, a query about 0.02 s.
* Every call has a deadline. A call that does not answer in time gets the child killed with SIGKILL (its whole process
  group), and the policy fails from then on rather than starting another: `PettaChainerError`, kind `timeout`.
* A policy object has a budget for all of its calls together (`PETTACHAINER_BUDGET_SECONDS`).
* The child is replaced by a fresh one after `PETTACHAINER_RECYCLE_AFTER` knowledge bases (150). Measured: adding a
  statement gets slower by about 0.1 ms for every knowledge base the process already holds, whatever its statements
  are called (a two-link route: 14 ms in a fresh process, 130 ms after 400), and the chainer has no call that drops
  one. A fresh process costs its 1.4 s; at 150 the slow-down has cost about twice that.
* The child's environment is the allowlisted names only; its load cache is inside the install directory; what it
  prints goes to a temporary file whose tail is quoted in an error. It watches for its parent's death and has a
  kernel CPU limit a little past the budget.
* The text sent to the chainer is built here from numbers and generated names (`S0`, `S1`, `l1`): no node name, paper
  id or other text of a request or of the knowledge base ever reaches it.

How a route becomes a query
---------------------------
These are the spike's assumptions (docs/pettachainer_spike/RESULTS.md), and the ones `beta_variance` makes:

* the premise is the statement `(S0)` stored with the premise's truth value, `(STV 1.0 1.0)` by default;
* link i with truth value (s, c) is the rule `(Implication (S<i-1>) (S<i>))` with `(STV s c)`: s is read as
  P(S<i> | S<i-1>). A link that states its own "without" side (a `tvp.Rule`), or a policy built with `without=`, is
  written with both sides, `(CTV (STV s c) (STV s' c'))`; otherwise the chainer is told nothing about the other side;
* the route's truth value is the chainer's answer to `(: $prf (S<n>) $tv)`; the answer for every `S<i>` on the way is
  kept as that hop's step, with the chainer's proof;
* a revision of two conclusions is two facts on one statement under two proof names, and the chainer's answer for it.

Each route and each revision gets a knowledge base of its own. That is what makes this "the same routes, valued by
another rule set". It is NOT what PeTTaChainer does with a whole knowledge base: there a direct rule beside a route
from the same premise is not revised with it (IN_RUNTIME.md, "What the chainer does with a whole item").
"""
from __future__ import annotations

import json
import math
import os
import select
import signal
import subprocess
import tempfile
import threading
import time
import weakref
from pathlib import Path
from typing import Any, Optional, Sequence

from core import tv_policy as tvp

__all__ = ["PINS_FILE", "DRIVER", "PettaChainerError", "PettaChainerRuntime", "PettaChainerPolicy", "read_pins",
           "default_home", "install_problem", "installed", "parse_answer", "format_stv"]

_REPO = Path(__file__).resolve().parents[2]
PINS_FILE = _REPO / "scripts" / "pettachainer.pins"
DRIVER = Path(__file__).resolve().with_name("pettachainer_driver.py")
SETUP_HINT = "run `bash scripts/setup_pettachainer.sh` (docs/pettachainer_spike/IN_RUNTIME.md)"

#: the names of the service's environment the child may see; nothing else (no API key, no token) reaches it
CHILD_ENV_KEEP = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR", "SWI_HOME_DIR", "DYLD_LIBRARY_PATH", "LD_LIBRARY_PATH")
DEFAULT_STEPS = 100
_STDERR_TAIL = 1500


def _seconds(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


# Read once, when this module is first imported, which is in the service's own process (a request is validated there,
# `AtlasRequest.validate`). The ranker builds its policy later, inside the forked child of our own engine, whose
# environment has been cut down to an allowlist (core/metta_runtime.py `_scrub_environment`); the child inherits these.
#: `PETTACHAINER_HOME`, or `<repo>/.petta_chainer` (where scripts/setup_pettachainer.sh installs)
HOME: Path = Path(os.environ.get("PETTACHAINER_HOME") or (_REPO / ".petta_chainer"))
#: seconds one call (one route or one revision) may take before the chainer's process is killed
CALL_TIMEOUT_S: float = _seconds("PETTACHAINER_CALL_TIMEOUT_SECONDS", 20.0)
#: seconds the chainer may take to load (about 1.5 s with its load cache, about 17 s without)
START_TIMEOUT_S: float = _seconds("PETTACHAINER_START_TIMEOUT_SECONDS", 120.0)
#: seconds all the calls of one policy object (one request) may take together; 0 for no budget
BUDGET_S: float = _seconds("PETTACHAINER_BUDGET_SECONDS", 120.0)
#: knowledge bases one chainer process holds before it is replaced by a fresh one (see the module text); 0 for never
RECYCLE_AFTER: int = int(_seconds("PETTACHAINER_RECYCLE_AFTER", 150))
#: what the chainer's process is given of the environment, as it was when this module was imported
_ENV_AT_IMPORT: dict[str, str] = {name: os.environ[name] for name in CHILD_ENV_KEEP if name in os.environ}


def default_home() -> Path:
    return Path(HOME)


def read_pins(path: Path = PINS_FILE) -> dict[str, str]:
    """The KEY=VALUE lines of scripts/pettachainer.pins."""
    pins: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            pins[key.strip()] = value.strip()
    return pins


class PettaChainerError(tvp.TvPolicyError):
    """PeTTaChainer could not answer. `kind`: `unavailable` (not installed, or installed at other commits), `start`
    (the child did not come up), `timeout` (a deadline or the budget; the child was killed), `crash` (the child died),
    `query` (the chainer refused the statements or gave no single answer)."""

    def __init__(self, message: str, *, kind: str = "query") -> None:
        super().__init__(message)
        self.kind = kind


def _head_commit(checkout: Path) -> Optional[str]:
    """The commit a checkout is at, read from its files (no git process)."""
    try:
        head = (checkout / ".git" / "HEAD").read_text(encoding="utf-8").strip()
        if head.startswith("ref:"):
            return (checkout / ".git" / head.split(None, 1)[1]).read_text(encoding="utf-8").strip()
        return head
    except OSError:
        return None


def install_problem(home: Optional[os.PathLike | str] = None) -> Optional[str]:
    """None when PeTTaChainer is installed under `home` at the pinned commits; otherwise what is wrong, in a sentence
    that names the fix. Looks at files only: nothing is imported and no process is started."""
    home = Path(home) if home is not None else default_home()
    chainer, petta = home / "repos" / "PeTTaChainer", home / "PeTTa"
    python = chainer / ".venv" / "bin" / "python"
    if not (chainer / "pettachainer" / "pettachainer.py").is_file() or not python.is_file():
        return f"PeTTaChainer is not installed at {home}: {SETUP_HINT}"
    if not (home / "INSTALLED").is_file():
        return f"the PeTTaChainer install at {home} did not finish: {SETUP_HINT}"
    try:
        pins = read_pins()
    except OSError:
        return f"{PINS_FILE} cannot be read, so the installed PeTTaChainer cannot be checked against its pin"
    for what, checkout, key in (("PeTTaChainer", chainer, "PETTACHAINER_SHA"), ("its PeTTa", petta, "PETTACHAINER_PETTA_SHA")):
        at = _head_commit(checkout)
        if at != pins.get(key):
            return (f"{what} at {checkout} is at {str(at)[:12]}, not at the pinned {str(pins.get(key))[:12]} "
                    f"(scripts/pettachainer.pins): {SETUP_HINT}")
    if not DRIVER.is_file():
        return f"{DRIVER} is missing"
    return None


def installed(home: Optional[os.PathLike | str] = None) -> bool:
    return install_problem(home) is None


# ── the chainer's text ──────────────────────────────────────────────────────────

def format_stv(tv: Sequence[float]) -> str:
    """`(STV s c)` with both numbers written so they read back exactly."""
    s, c = float(tv[0]), float(tv[1])
    if not (math.isfinite(s) and math.isfinite(c) and 0.0 <= s <= 1.0 and 0.0 <= c <= 1.0):
        raise PettaChainerError(f"not a truth value: {tv!r}")
    return f"(STV {s!r} {c!r})"


def _read(text: str) -> Any:
    """One s-expression as nested lists of strings."""
    tokens = text.replace("(", " ( ").replace(")", " ) ").split()
    stack: list[list] = [[]]
    for tok in tokens:
        if tok == "(":
            stack.append([])
        elif tok == ")":
            if len(stack) < 2:
                raise ValueError(text)
            done = stack.pop()
            stack[-1].append(done)
        else:
            stack[-1].append(tok)
    if len(stack) != 1 or len(stack[0]) != 1:
        raise ValueError(text)
    return stack[0][0]


def _show(tree: Any) -> str:
    return "(" + " ".join(_show(x) for x in tree) + ")" if isinstance(tree, list) else str(tree)


def parse_answer(text: str) -> dict:
    """`(: proof (statement) (STV s c))` -> {"proof", "how", "strength", "confidence"}. `how` is the head of the proof:
    `by` (a rule applied), `merge/revision`, `specializes`, ...; `stored` for a fact read as it is."""
    try:
        tree = _read(text)
        colon, proof, _statement, tv = tree
        if colon != ":" or tv[0] != "STV":
            raise ValueError(text)
        return {"proof": _show(proof), "how": proof[0] if isinstance(proof, list) else "stored",
                "strength": float(tv[1]), "confidence": float(tv[2])}
    except (ValueError, IndexError, TypeError):
        raise PettaChainerError(f"PeTTaChainer's answer is not `(: proof statement (STV s c))`: {text[:300]}") from None


# ── the child ───────────────────────────────────────────────────────────────────

def _kill(proc: Optional[subprocess.Popen]) -> None:
    """SIGKILL the child and its process group, close its pipes and collect it. Safe to call twice."""
    if proc is None:
        return
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.kill()
            except OSError:
                pass
    for stream in (proc.stdin, proc.stdout):
        try:
            if stream is not None:
                stream.close()
        except OSError:
            pass
    try:
        proc.wait(timeout=5)
    except (subprocess.TimeoutExpired, OSError):
        pass


class PettaChainerRuntime:
    """One PeTTaChainer process at one `k`. `run(...)` is one knowledge base and its questions.

        with PettaChainerRuntime(k=800) as chainer:
            answers = chainer.run(["(: premise (S0) (STV 1.0 1.0))", "(: l1 (Implication (S0) (S1)) (STV 0.5 0.7))"],
                                  ["(: $prf (S1) $tv)"])

    The child starts on the first `run`. After a timeout, a crash or a spent budget the runtime stays failed: every later
    call raises the same error at once, so one stuck query costs one deadline and not one per route."""

    def __init__(self, k: float = tvp.BETA_VARIANCE_K, home: Optional[os.PathLike | str] = None, *,
                 call_deadline_s: Optional[float] = None, start_deadline_s: Optional[float] = None,
                 budget_s: Optional[float] = None, recycle_after: Optional[int] = None,
                 load_cache: Optional[os.PathLike | str] = None) -> None:
        self.home = Path(home) if home is not None else default_home()
        self.k = float(k)
        self.call_deadline_s = float(call_deadline_s if call_deadline_s is not None else CALL_TIMEOUT_S)
        self.start_deadline_s = float(start_deadline_s if start_deadline_s is not None else START_TIMEOUT_S)
        self.budget_s = float(budget_s if budget_s is not None else BUDGET_S)
        self.recycle_after = int(recycle_after if recycle_after is not None else RECYCLE_AFTER)
        self._held = 0                       # knowledge bases in the running process
        #: where the child keeps PeTTaChainer's compiled library (scripts/setup_pettachainer.sh fills it at install)
        self.load_cache = Path(load_cache) if load_cache is not None else self.home / "cache" / "petta_loads"
        self._proc: Optional[subprocess.Popen] = None
        self._stderr: Any = None
        self._buffer = b""
        self._failed: Optional[PettaChainerError] = None
        self._lock = threading.Lock()
        self._next = 0
        self._finalizer: Any = None
        #: the running child's first message (its Python, its pid, how long the chainer took to load)
        self.hello: dict = {}
        #: what a caller may report: how the child came up and what the calls cost
        self.stats: dict[str, Any] = {"started": False, "processes": 0, "load_seconds": None, "start_seconds": 0.0,
                                      "calls": 0, "wall_seconds": 0.0, "chainer_seconds": 0.0, "python": None,
                                      "pid": None, "peak_rss_mb": None}

    @property
    def failure(self) -> Optional[PettaChainerError]:
        """The error that ended this runtime (a timeout, a crash, a spent budget, a start that failed), or None."""
        return self._failed

    # -- life cycle
    def __enter__(self) -> "PettaChainerRuntime":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def close(self) -> None:
        """Stop the child. A closed runtime starts a new child on its next `run` unless it had failed."""
        with self._lock:
            self._stop()

    def _stop(self) -> None:
        if self._finalizer is not None:
            self._finalizer.detach()
            self._finalizer = None
        _kill(self._proc)
        self._proc = None
        if self._stderr is not None:
            try:
                self._stderr.close()
            except OSError:
                pass
            self._stderr = None
        self._buffer = b""

    def _fail(self, message: str, kind: str) -> PettaChainerError:
        tail = self._stderr_tail()
        self._stop()
        self._failed = PettaChainerError(message + (f"; the child's last output: {tail}" if tail else ""), kind=kind)
        return self._failed

    def _stderr_tail(self) -> str:
        try:
            self._stderr.flush()
            size = self._stderr.seek(0, os.SEEK_END)
            self._stderr.seek(max(0, size - _STDERR_TAIL))
            lines = [ln for ln in self._stderr.read().decode("utf-8", "replace").splitlines() if ln.strip()]
            return " | ".join(lines[-4:])[-_STDERR_TAIL:]
        except (OSError, AttributeError, ValueError):
            return ""

    def _start(self) -> None:
        problem = install_problem(self.home)
        if problem:
            self._failed = PettaChainerError(problem, kind="unavailable")
            raise self._failed
        cache = self.load_cache
        try:
            cache.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        env = dict(_ENV_AT_IMPORT)
        env.update({name: os.environ[name] for name in CHILD_ENV_KEEP if name in os.environ})
        # the child reads PeTTaChainer's compiled library from this cache and may write it there; never under ~
        env.update(PETTA_LOAD_CACHE=str(cache), HOME=str(self.home), XDG_CACHE_HOME=str(self.home / "cache"),
                   PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
        python = self.home / "repos" / "PeTTaChainer" / ".venv" / "bin" / "python"
        cpu_backstop = self.start_deadline_s + self.budget_s + 30.0
        self._stderr = tempfile.TemporaryFile()
        began = time.monotonic()
        try:
            # -I: the interpreter ignores PYTHON* variables and the working directory; start_new_session: the child is
            # the leader of a process group of its own, so the kill reaches anything it starts
            self._proc = subprocess.Popen([str(python), "-I", str(DRIVER), repr(self.k), repr(cpu_backstop)],
                                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._stderr,
                                          env=env, cwd=str(self.home), start_new_session=True, close_fds=True)
        except OSError as exc:
            raise self._fail(f"PeTTaChainer's interpreter could not be started: {exc}", "start") from None
        self._finalizer = weakref.finalize(self, _kill, self._proc)
        hello = self._read_message(began + self.start_deadline_s)
        if hello is None:
            raise self._fail(f"PeTTaChainer did not load within {self.start_deadline_s:g} s and was killed", "timeout")
        if not hello.get("ready"):
            raise self._fail(f"PeTTaChainer did not load: {hello.get('error')}", "start")
        self._held = 0
        self.hello = hello
        self.stats.update(started=True, load_seconds=hello.get("load_seconds"), python=hello.get("python"),
                          pid=hello.get("pid"), processes=self.stats["processes"] + 1,
                          peak_rss_mb=self._peak(hello),
                          start_seconds=self.stats["start_seconds"] + (time.monotonic() - began))

    def _peak(self, message: dict) -> Optional[float]:
        """The largest resident set any of this runtime's processes reported, in MB."""
        now = round(float(message.get("peak_rss_bytes") or 0) / (1024 * 1024), 1) or None
        before = self.stats.get("peak_rss_mb")
        return max(x for x in (now, before) if x is not None) if (now or before) else None

    def _read_message(self, deadline: float) -> Optional[dict]:
        """The child's next line as JSON; None at the deadline. Raises when the child is gone."""
        fd = self._proc.stdout.fileno()
        while b"\n" not in self._buffer:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            ready, _, _ = select.select([fd], [], [], min(remaining, 1.0))
            if not ready:
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                status = self._proc.wait()
                raise self._fail(f"PeTTaChainer's process ended (status {status}) before it answered", "crash")
            self._buffer += chunk
        line, self._buffer = self._buffer.split(b"\n", 1)
        try:
            return json.loads(line)
        except ValueError:
            raise self._fail(f"PeTTaChainer's process sent a line that is not JSON: {line[:200]!r}", "crash") from None

    # -- one knowledge base
    def run(self, atoms: Sequence[str], queries: Sequence[str], *, complete: Sequence[str] = (),
            steps: int = DEFAULT_STEPS) -> list[list[str]]:
        """Add `atoms` to a fresh knowledge base (after declaring the predicates of `complete` complete) and ask each of
        `queries` with `steps` search steps. One list of answers per query, each the chainer's own text."""
        with self._lock:
            if self._failed is not None:
                raise self._failed
            if self.budget_s > 0 and self.stats["wall_seconds"] + self.stats["start_seconds"] >= self.budget_s:
                raise self._fail(f"PeTTaChainer's budget of {self.budget_s:g} s for one policy was spent", "timeout")
            if self._proc is not None and 0 < self.recycle_after <= self._held:
                self._stop()                 # a fresh process: this one has slowed down under what it holds
            if self._proc is None:
                self._start()
            self._next += 1
            self._held += 1
            request = {"id": self._next, "kb": f"kb{self._next}", "complete": list(complete), "atoms": list(atoms),
                       "queries": list(queries), "steps": int(steps)}
            began = time.monotonic()
            deadline = began + self.call_deadline_s
            if self.budget_s > 0:
                deadline = min(deadline, began + max(0.5, self.budget_s - self.stats["wall_seconds"]
                                                     - self.stats["start_seconds"]))
            try:
                self._proc.stdin.write((json.dumps(request) + "\n").encode("utf-8"))
                self._proc.stdin.flush()
            except (BrokenPipeError, OSError):
                raise self._fail("PeTTaChainer's process is gone", "crash") from None
            reply = self._read_message(deadline)
            spent = time.monotonic() - began
            self.stats["calls"] += 1
            self.stats["wall_seconds"] += spent
            if reply is None:
                raise self._fail(f"PeTTaChainer did not answer within {deadline - began:g} s and was killed", "timeout")
            if reply.get("id") != request["id"]:
                raise self._fail("PeTTaChainer's process answered out of turn", "crash")
            if not reply.get("ok"):
                # the chainer refused this knowledge base; the process is alive and the next call is unaffected
                raise PettaChainerError(f"PeTTaChainer refused the statements: {reply.get('error')}", kind="query")
            self.stats["chainer_seconds"] += float(reply.get("seconds") or 0.0)
            self.stats["peak_rss_mb"] = self._peak(reply)
            return [list(r) for r in reply["results"]]

    def ask(self, atoms: Sequence[str], queries: Sequence[str], **kwargs: Any) -> list[dict]:
        """`run`, with each query's single answer parsed (`parse_answer`). A query with no answer or several raises."""
        out = []
        for query, answers in zip(queries, self.run(atoms, queries, **kwargs)):
            if len(answers) != 1:
                raise PettaChainerError(f"PeTTaChainer gave {len(answers)} answers to {query}, not one"
                                        + (f": {' '.join(answers)[:300]}" if answers else ""), kind="query")
            out.append(parse_answer(answers[0]))
        return out


# ── the policy ──────────────────────────────────────────────────────────────────

class PettaChainerPolicy(tvp.Policy):
    """Routes valued, and conclusions revised, by PeTTaChainer itself. `get_policy("pettachainer", k=...)`.

    The same interface as the other policies, so core/atlas_tv.py applies the contract's read-out to its numbers as to
    any other rule set's. Results are remembered per object: a route or a pair seen twice is asked once."""
    name = "pettachainer"
    version = "pettachainer/1"
    fixed_k = None
    default_k = tvp.BETA_VARIANCE_K
    uses_without = True
    route_formula = ("PeTTaChainer's own: the premise as a fact (S0), link i as the rule (Implication (S<i-1>) (S<i>)) "
                     "with (STV s c), or (CTV (STV s c) (STV s' c')) when a \"without\" side is stated; the answer to "
                     "(: $prf (S<n>) $tv) in a knowledge base that holds this route only")
    combine_formula = ("PeTTaChainer's own: the two conclusions as two facts on one statement under two proof names; the "
                       "answer to (: $prf (S) $tv), which the chainer reaches by merge/revision")

    def __init__(self, *, k: Optional[float] = None, without: Optional[tvp.TruthLike] = None, complete: bool = False,
                 steps: int = DEFAULT_STEPS, home: Optional[os.PathLike | str] = None,
                 runtime: Optional[PettaChainerRuntime] = None) -> None:
        self._without_given = without is not None
        super().__init__(k=k, without=without)
        self.complete = bool(complete)
        self.steps = int(steps)
        if self.steps < 1:
            raise tvp.TvPolicyError("steps must be at least 1")
        if runtime is not None:
            if float(runtime.k) != self.k:
                raise tvp.TvPolicyError(f"the PeTTaChainer process runs at k = {runtime.k:g}, not {self.k:g}: k is one "
                                        f"setting for a whole chainer process")
            self.runtime = runtime
        else:
            problem = install_problem(home)
            if problem:
                raise tvp.TvPolicyUnavailable(f"the pettachainer policy runs PeTTaChainer itself, and {problem}")
            self.runtime = PettaChainerRuntime(self.k, home)
        self._memo: dict[tuple, tvp.Valuation] = {}
        try:
            self.pins = read_pins()
        except OSError:
            self.pins = {}
        self.source = (f"PeTTaChainer itself (github.com/rTreutlein/PeTTaChainer at "
                       f"{self.pins.get('PETTACHAINER_SHA', '?')[:7]}, on PeTTa {self.pins.get('PETTACHAINER_PETTA_SHA', '?')[:7]} "
                       f"of github.com/rTreutlein/PeTTa), run in a child process by core/pettachainer_runtime.py; no "
                       f"formula of ours")

    def close(self) -> None:
        """Stop the chainer's process. Remembered results stay; another call starts a new process."""
        self.runtime.close()

    @property
    def failure(self) -> Optional[PettaChainerError]:
        """The error that ended the chainer's process for this policy, or None. Once set, every route fails with it."""
        return self.runtime.failure

    # -- what the chainer is told
    def _rule_tv(self, link: tvp.TV, without: tvp.TV, own: bool) -> tuple[str, Optional[tvp.TV]]:
        """The rule's truth value as text, and the "without" side it states (None: one-sided, nothing is said)."""
        if own or self._without_given:
            return f"(CTV {format_stv(link)} {format_stv(without)})", without
        return format_stv(link), None

    def route(self, links: Sequence[tvp.TruthLike], premise: tvp.TruthLike = tvp.CERTAIN_PREMISE) -> tvp.Valuation:
        start = tvp._tv(premise, "the premise")
        sides = tvp._sides(links, self.without)
        key = ("route", start, tuple((w, wo, bool(rule is not None and rule.two_sided)) for w, wo, rule in sides))
        if key in self._memo:
            return self._memo[key]
        atoms = [f"(: premise (S0) {format_stv(start)})"]
        stated: list[tuple[tvp.TV, Optional[tvp.TV], bool, Optional[tvp.Rule]]] = []
        for hop, (link, without, rule) in enumerate(sides, start=1):
            own = rule is not None and rule.two_sided
            text, told = self._rule_tv(link, without, own)
            atoms.append(f"(: l{hop} (Implication (S{hop - 1}) (S{hop})) {text})")
            stated.append((link, told, own, rule))
        queries = [f"(: $prf (S{hop}) $tv)" for hop in range(1, len(sides) + 1)]
        complete = [f"S{hop}" for hop in range(1, len(sides) + 1)] if self.complete else []
        answers = self.runtime.ask(atoms, queries, complete=complete, steps=self.steps)
        steps = []
        two_sided = 0
        for hop, (answer, (link, told, own, rule)) in enumerate(zip(answers, stated), start=1):
            two_sided += int(own)
            steps.append({"hop": hop, "rule": "PeTTaChainer", "link": list(link),
                          "without": None if told is None else list(told), "without_from_the_link": own,
                          "without_source": rule.source if own else None, "strength": answer["strength"],
                          "confidence": answer["confidence"], "proof": answer["proof"]})
        last = answers[-1]
        out = tvp.Valuation(last["strength"], last["confidence"], self.label, hops=len(steps), steps=tuple(steps),
                            detail={"two_sided_links": two_sided, "proof": last["proof"]})
        self._memo[key] = out
        return out

    def revise(self, a: tvp.TruthLike, b: tvp.TruthLike) -> tvp.Valuation:
        ta, tb = tvp._tv(a), tvp._tv(b)
        key = ("revise", ta, tb)
        if key in self._memo:
            return self._memo[key]
        answer = self.runtime.ask([f"(: a (S) {format_stv(ta)})", f"(: b (S) {format_stv(tb)})"],
                                  ["(: $prf (S) $tv)"], steps=self.steps)[0]
        out = tvp.Valuation(answer["strength"], answer["confidence"], self.label, detail={"proof": answer["proof"]})
        self._memo[key] = out
        return out

    def describe(self) -> dict:
        out = super().describe()
        if not self._without_given and out.get("without"):
            out["without"]["meaning"] = ("not stated: a link that does not give its own \"without\" side is written as a "
                                         "one-sided rule and the chainer supplies what it supplies (with nothing else "
                                         "stored: strength 0.5 at no evidence)")
        return out

    def _parameters(self) -> dict:
        return {"engine": "PeTTaChainer", "pettachainer_commit": self.pins.get("PETTACHAINER_SHA"),
                "petta_commit": self.pins.get("PETTACHAINER_PETTA_SHA"), "steps": self.steps,
                "complete_predicates": self.complete, "without_stated_for_every_link": self._without_given,
                "one_knowledge_base_per": "route and per revision",
                "process": {key: value for key, value in self.runtime.stats.items() if key != "pid"}}

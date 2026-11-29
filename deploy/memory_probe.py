#!/usr/bin/env python3
"""Check, on the host it runs on, that a PeTTa child is bounded in memory and that its parent survives a bomb.

Run it inside the container (`docker compose exec pln python /app/deploy/memory_probe.py`) or on any Linux host
with the service installed; `deploy/linux_memory_test.sh` wraps it. It prints one line per check:

    PASS <check>: <what was seen>
    FAIL <check>: <what was seen>
    SKIP <check>: <why it does not apply here>

and exits 0 when no check FAILed, 1 otherwise. It drives the runtime the way tests/test_metta_runtime.py and
tests/test_petta_sandbox.py do (`PettaRuntime(...).run_program`, `_fork_child` + `_child_prepare`), and calls no
model and no network service (except `--health-url`, if given).

The checks (core/metta_runtime.py's docstring, "Memory is bounded by PETTA_MEMORY_LIMIT_MB", is the reference):

  pool-cap        Linux: the cgroup's memory.max holds parent budget + PLN_WORKER_POOL_SIZE x (PETTA_MEMORY_LIMIT_MB +
                  slot overhead) + tmpfs (deploy/README.md, 'Memory'). The per-child limit says nothing about N
                  children at once.
  petta-ready     the real PeTTa runs `!(+ 1 2)` here.
  rlimit-prepared Linux: a child prepared by `_child_prepare` has a finite RLIMIT_AS of at least limit + 1 GB slack,
                  and the parent's own RLIMIT_AS is unchanged. macOS: SKIP (the kernel refuses a finite RLIMIT_AS
                  with EINVAL), so there only the watchdog applies.
  rlimit-petta    Linux: a REAL PeTTa child, read from /proc/<pid>/limits while it runs, has a finite
                  "Max address space".
  bomb-watchdog   the review's `let*`/`atom_concat` doubling program is stopped with kind="memory", quickly, the
                  child is reaped, and the next program in the same parent still answers. Every platform.
  wall-python     Linux: with the watchdog switched off in the child, an allocation past the RLIMIT_AS wall fails
                  with MemoryError inside the child (the kernel's wall, not the sampler, stopped it). The allocation
                  is never touched, so it costs no memory even if the wall were missing.
  wall-petta      Linux, only after wall-python passed: the same with a real PeTTa child and a bigger doubling
                  program. Stopped by the wall, it fails inside the child (a resource error or a crash), NOT by a
                  SIGKILL (which would mean the cgroup OOM killer or the deadline did it), and the parent goes on.
  parent-alive    this process (the PeTTa children's parent) is alive and its RSS is reported; with --health-url,
                  the server answers /health too.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP_DIR = Path(os.environ.get("PLN_APP_DIR") or HERE.parent / "pln_chat")
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import config  # noqa: E402
import core.metta_runtime as mr  # noqa: E402
from core.metta_runtime import MettaRuntimeError, PettaRuntime  # noqa: E402

LINUX = sys.platform.startswith("linux")
MB = 1024 * 1024
FAILURES: list[str] = []


def report(status: str, check: str, detail: str) -> None:
    if status == "FAIL":
        FAILURES.append(check)
    print(f"{status} {check}: {detail}", flush=True)


def doubling_program(doublings: int) -> str:
    """tests/test_petta_sandbox.py's `_doubling_program`: the 2026-11 review's reproduction (every builtin allowed)."""
    seed = "0123456789" * 6
    steps = " ".join(f"($s{i} (atom_concat $s{i - 1} $s{i - 1}))" for i in range(1, doublings + 1))
    return f'!(let $s0 "{seed}" (let* ({steps}) (size-atom (cons-atom $s{doublings} ()))))'


def process_gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    # still listed: a zombie counts as gone only once reaped, which run_program does before it returns
    try:
        with open(f"/proc/{pid}/stat") as handle:
            return handle.read().split(")")[-1].split()[0] == "Z"
    except OSError:
        return False


def wait_until(predicate, timeout_s: float) -> bool:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


def cgroup_memory_max() -> int | None:
    """The memory cap of this process's cgroup in bytes (v2, then v1); None when there is none or no cgroup fs."""
    candidates = [Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")]
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            parts = line.split(":", 2)
            if len(parts) == 3 and parts[0] == "0":                 # v2: the unified hierarchy's own path
                candidates.insert(0, Path("/sys/fs/cgroup") / parts[2].lstrip("/") / "memory.max")
    except OSError:
        pass
    for path in candidates:
        try:
            raw = path.read_text().strip()
        except OSError:
            continue
        if raw == "max":
            return None
        value = int(raw)
        return None if value >= 1 << 60 else value                   # v1 reports "no limit" as a huge number
    return None


def check_pool_cap(limit_mb: int, parent_budget_mb: int, slot_overhead_mb: int, tmpfs_mb: int) -> None:
    """deploy/README.md's arithmetic: parent + slots x (child limit + overhead) + tmpfs <= the cgroup's memory.max."""
    pool = config.PLN_WORKER_POOL_SIZE
    slots = max(1, pool)                                             # inline mode (0) still runs one child at a time
    need = parent_budget_mb + slots * (limit_mb + slot_overhead_mb) + tmpfs_mb
    formula = (f"parent {parent_budget_mb} + {slots} slot(s) x (PETTA_MEMORY_LIMIT_MB {limit_mb} + overhead "
               f"{slot_overhead_mb}) + tmpfs {tmpfs_mb} = {need} MB")
    if not LINUX:
        report("SKIP", "pool-cap", f"not Linux (no cgroup to read); {formula}")
        return
    cap = cgroup_memory_max()
    if cap is None:
        report("FAIL", "pool-cap", f"no cgroup memory cap: {slots} children may use {slots} x {limit_mb} MB with "
                                   f"nothing above them (set mem_limit / MemoryMax=); {formula}")
        return
    verdict = "PASS" if need <= cap // MB else "FAIL"
    report(verdict, "pool-cap", f"cgroup memory.max = {cap // MB} MB >= {formula}" if verdict == "PASS"
           else f"cgroup memory.max = {cap // MB} MB < {formula}")


def check_petta_ready() -> bool:
    try:
        ok = PettaRuntime().run_program("", ["!(+ 1 2)"], deadline_s=30) == [["3"]]
    except Exception as exc:  # noqa: BLE001 - report whatever stops it
        report("FAIL", "petta-ready", f"{type(exc).__name__}: {exc}")
        return False
    report("PASS" if ok else "FAIL", "petta-ready", f"PETTA_HOME={config.PETTA_HOME}")
    return ok


def _prepared_child_limits(conn, limit_mb: int) -> None:
    mr._child_prepare(None, parent_pid=None, keep_fds=(conn.fileno(),), memory_limit_mb=limit_mb)
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    mr._send(conn, {"kind": "result", "soft": soft, "hard": hard, "infinity": resource.RLIM_INFINITY,
                    "address_space": mr._address_space_bytes()})


def check_rlimit_prepared(limit_mb: int) -> bool:
    if not LINUX:
        report("SKIP", "rlimit-prepared", "macOS refuses a finite RLIMIT_AS (EINVAL): watchdog-only mode here")
        return False
    parent_before = resource.getrlimit(resource.RLIMIT_AS)
    child = mr._fork_child(_prepared_child_limits, limit_mb)
    try:
        message = child.wait_message(time.monotonic() + 30)
    finally:
        child.close()
    parent_after = resource.getrlimit(resource.RLIMIT_AS)
    soft, infinity = message["soft"], message["infinity"]
    floor = (limit_mb + mr._ADDRESS_SPACE_SLACK_MB) * MB
    ok = soft != infinity and soft >= floor and parent_after == parent_before
    report("PASS" if ok else "FAIL", "rlimit-prepared",
           f"child RLIMIT_AS soft = {'unlimited' if soft == infinity else f'{soft // MB} MB'} "
           f"(address space after prepare {(message['address_space'] or 0) // MB} MB; floor limit + slack = "
           f"{floor // MB} MB); parent RLIMIT_AS {'unchanged' if parent_after == parent_before else 'CHANGED'}")
    return ok


def check_rlimit_petta(limit_mb: int) -> None:
    if not LINUX:
        report("SKIP", "rlimit-petta", "no /proc/<pid>/limits and no finite RLIMIT_AS on macOS")
        return
    rt = PettaRuntime(memory_limit_mb=limit_mb)
    kb = "(= (spin $n) (if (== $n 0) done (spin (- $n 1))))"
    outcome: dict = {}

    def run() -> None:
        try:
            outcome["result"] = rt.run_program(kb, ["!(spin 200000000)"], deadline_s=6)
        except MettaRuntimeError as exc:
            outcome["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    rt.last_pid = None
    thread.start()
    seen = None
    end = time.monotonic() + 10
    while time.monotonic() < end and thread.is_alive():
        pid = rt.last_pid
        if pid:
            try:
                for line in Path(f"/proc/{pid}/limits").read_text().splitlines():
                    if line.startswith("Max address space"):
                        soft = line.split()[3]
                        if soft != "unlimited":
                            seen = int(soft)
            except OSError:
                pass
            if seen:
                break
        time.sleep(0.002)
    thread.join(15)
    how = "answered" if "result" in outcome else f"ended with kind={getattr(outcome.get('error'), 'kind', '?')}"
    if seen:
        report("PASS", "rlimit-petta", f"real PeTTa child: Max address space = {seen // MB} MB (program {how})")
    else:
        report("FAIL", "rlimit-petta", f"never saw a finite Max address space on the PeTTa child (program {how})")


def check_bomb_watchdog(limit_mb: int) -> None:
    rt = PettaRuntime(stack_limit_mb=64, memory_limit_mb=limit_mb)
    started = time.monotonic()
    try:
        rt.run_program("", [doubling_program(22)], deadline_s=60)
    except MettaRuntimeError as exc:
        elapsed = time.monotonic() - started
        reaped = wait_until(lambda: process_gone(rt.last_pid), 5)
        ok = exc.kind == "memory" and elapsed < 20 and reaped
        report("PASS" if ok else "FAIL", "bomb-watchdog",
               f"kind={exc.kind!r} after {elapsed:.2f} s, child {'reaped' if reaped else 'STILL THERE'}: {exc}")
    else:
        report("FAIL", "bomb-watchdog", f"the bomb ran to the end ({rt.last_run})")
    try:
        after = rt.run_program("(Foo a)", ["!(match &self (Foo $x) $x)"], deadline_s=30)
        report("PASS" if after == [["a"]] else "FAIL", "bomb-watchdog-next", f"next program answered {after}")
    except Exception as exc:  # noqa: BLE001
        report("FAIL", "bomb-watchdog-next", f"{type(exc).__name__}: {exc}")


def _wall_python_child(conn, limit_mb: int) -> None:
    mr._start_memory_watchdog = lambda _mb: None          # this child only (it is a fork): leave the wall alone
    mr._child_prepare(None, parent_pid=None, keep_fds=(conn.fileno(),), memory_limit_mb=limit_mb)
    size = (limit_mb + mr._ADDRESS_SPACE_SLACK_MB + 512) * MB
    try:
        block = bytearray(size)                            # zero pages from mmap: address space, never touched
    except MemoryError:
        mr._send(conn, {"kind": "result", "wall": True, "size_mb": size // MB})
        return
    del block
    mr._send(conn, {"kind": "result", "wall": False, "size_mb": size // MB})


def check_wall_python(limit_mb: int) -> bool:
    if not LINUX:
        report("SKIP", "wall-python", "no RLIMIT_AS wall on macOS; the watchdog is the only bound there")
        return False
    child = mr._fork_child(_wall_python_child, limit_mb)
    try:
        message = child.wait_message(time.monotonic() + 30)
    except MettaRuntimeError as exc:
        report("FAIL", "wall-python", f"the child died instead of failing the allocation: {exc}")
        return False
    finally:
        child.close()
    ok = bool(message and message.get("wall"))
    report("PASS" if ok else "FAIL", "wall-python",
           f"a {message.get('size_mb')} MB allocation with the watchdog off "
           + ("raised MemoryError in the child" if ok else "SUCCEEDED: RLIMIT_AS is not enforced"))
    return ok


def check_wall_petta(limit_mb: int, doublings: int) -> None:
    original = mr._start_memory_watchdog
    mr._start_memory_watchdog = lambda _mb: None           # inherited by the forked child; restored below
    rt = PettaRuntime(stack_limit_mb=64, memory_limit_mb=limit_mb)
    started = time.monotonic()
    try:
        rt.run_program("", [doubling_program(doublings)], deadline_s=60)
    except MettaRuntimeError as exc:
        elapsed = time.monotonic() - started
        killed = "SIGKILL" in str(exc)
        ok = exc.kind != "timeout" and not killed
        report("PASS" if ok else "FAIL", "wall-petta",
               f"watchdog off, {doublings} doublings: kind={exc.kind!r} after {elapsed:.2f} s"
               + (" (SIGKILL: the cgroup OOM killer or the deadline, not the wall)" if killed else "") + f": {exc}")
    else:
        report("FAIL", "wall-petta", f"the bomb ran to the end with the watchdog off ({rt.last_run})")
    finally:
        mr._start_memory_watchdog = original
    try:
        after = rt.run_program("(Foo a)", ["!(match &self (Foo $x) $x)"], deadline_s=30)
        report("PASS" if after == [["a"]] else "FAIL", "wall-petta-next", f"next program answered {after}")
    except Exception as exc:  # noqa: BLE001
        report("FAIL", "wall-petta-next", f"{type(exc).__name__}: {exc}")


def check_parent(health_url: str | None) -> None:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_mb = rss / MB if sys.platform == "darwin" else rss / 1024
    report("PASS", "parent-alive", f"pid {os.getpid()} survived every check; its peak RSS {rss_mb:.0f} MB")
    if health_url:
        try:
            with urllib.request.urlopen(health_url, timeout=10) as response:
                body = json.loads(response.read().decode("utf-8"))
            ok = body.get("status") == "ok"
            report("PASS" if ok else "FAIL", "server-health",
                   f"{health_url}: status={body.get('status')!r} runtime={body.get('runtime_name')!r} "
                   f"drugage_build_available={body.get('drugage_build_available')!r} "
                   f"api_key_required={body.get('api_key_required')!r}")
        except Exception as exc:  # noqa: BLE001
            report("FAIL", "server-health", f"{health_url}: {type(exc).__name__}: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit-mb", type=int, default=128,
                        help="per-child memory limit the bomb checks use (default 128, the smallest honoured)")
    parser.add_argument("--parent-budget-mb", type=int,
                        default=int(os.environ.get("PLN_DEPLOY_PARENT_BUDGET_MB", "768")),
                        help="what the API process itself is budgeted in the pool arithmetic (deploy/README.md)")
    parser.add_argument("--slot-overhead-mb", type=int, default=320,
                        help="per query slot on top of the child limit: watchdog overshoot 64 + worker fork 256")
    parser.add_argument("--tmpfs-mb", type=int, default=320,
                        help="tmpfs charged to the same cgroup (compose: /tmp 256 + logs 64; systemd: PrivateTmp)")
    parser.add_argument("--wall-doublings", type=int, default=25,
                        help="doublings of the watchdog-off PeTTa bomb (25: a ~2 GB string, past limit + 1 GB)")
    parser.add_argument("--no-wall-petta", action="store_true", help="skip the watchdog-off real-PeTTa bomb")
    parser.add_argument("--require-linux", action="store_true", help="FAIL instead of SKIP when not on Linux")
    parser.add_argument("--health-url", default=None, help="also GET this /health URL at the end")
    args = parser.parse_args()

    limit_mb = mr.resolve_memory_limit_mb(args.limit_mb)
    configured = mr.resolve_memory_limit_mb()
    print(f"INFO platform={sys.platform} python={sys.version.split()[0]} PETTA_HOME={config.PETTA_HOME} "
          f"PETTA_MEMORY_LIMIT_MB(configured)={configured} probe-limit={limit_mb} MB "
          f"PLN_WORKER_POOL_SIZE={config.PLN_WORKER_POOL_SIZE}", flush=True)
    if not LINUX:
        print("INFO not Linux: RLIMIT_AS checks are SKIPPED; this run exercises the watchdog only", flush=True)
        if args.require_linux:
            report("FAIL", "platform", f"{sys.platform} is not Linux and --require-linux was given")

    check_pool_cap(configured, args.parent_budget_mb, args.slot_overhead_mb, args.tmpfs_mb)
    if not check_petta_ready():
        print("INFO PeTTa cannot run here; the PeTTa checks are not attempted", flush=True)
        check_parent(args.health_url)
        print(f"SUMMARY FAIL ({', '.join(FAILURES)})", flush=True)
        return 1
    check_rlimit_prepared(limit_mb)
    check_rlimit_petta(limit_mb)
    check_bomb_watchdog(limit_mb)
    if check_wall_python(limit_mb):
        if args.no_wall_petta:
            report("SKIP", "wall-petta", "--no-wall-petta")
        else:
            check_wall_petta(limit_mb, args.wall_doublings)
    elif LINUX:
        report("SKIP", "wall-petta", "not attempted: wall-python did not show a working wall")
    else:
        report("SKIP", "wall-petta", "no RLIMIT_AS wall on macOS")
    check_parent(args.health_url)
    print(f"SUMMARY {'FAIL' if FAILURES else 'PASS'}" + (f" ({', '.join(FAILURES)})" if FAILURES else ""), flush=True)
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())

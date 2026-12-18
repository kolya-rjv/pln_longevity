"""The child process that holds PeTTaChainer. Run by PeTTaChainer's own Python, never imported by the service.

    <PETTACHAINER_HOME>/repos/PeTTaChainer/.venv/bin/python -I pettachainer_driver.py <k>

core/pettachainer_runtime.py starts it, talks to it and kills it at a deadline. It is a separate interpreter (Python 3.10,
PeTTaChainer's lock file) with its own janus-swi and its own PeTTa, so the service's pinned PeTTa and this one never share
a process. Standard library and `pettachainer` only: nothing of the service is imported here.

Protocol: one JSON object per line. The first line out is `{"ready": true, ...}`. Then for each line in

    {"id": 7, "kb": "r7", "complete": ["S1"], "atoms": ["(: premise (S0) (STV 1.0 1.0))", ...],
     "queries": ["(: $prf (S1) $tv)", ...], "steps": 100}

one line out: `{"id": 7, "ok": true, "results": [[answer, ...], ...], "seconds": 0.02}` (one list of answers per query,
each answer the chainer's own text `(: proof statement (STV s c))`) or `{"id": 7, "ok": false, "error": "..."}`. Every
request gets a knowledge base of its own (`kb`), so no request reads another's statements. End of input ends the process.

`k` (PeTTaChainer's `evidence_confidence_k`) is one setting for the whole process and is read when a formula runs, so
it is given on the command line and set before anything is added; a different k is a different process.

Only PeTTaChainer's public Python API is used (`set_evidence_confidence_k`, `set_complete_predicate`, `add_atom`,
`query` with `timeout_sec=0`, which runs in this process), plus assigning `kb`, as its own timed-query worker does.
"""
import json
import os
import sys
import threading
import time


def _watch_parent(parent: int) -> None:
    """Exit when the process that started this one is gone (it was killed at its own deadline): a query that never
    returns would otherwise outlive it."""
    def watch() -> None:
        while True:
            time.sleep(1.0)
            if os.getppid() != parent:
                os._exit(3)
    threading.Thread(target=watch, daemon=True).start()


def _cpu_backstop(seconds: float) -> None:
    """Kernel-enforced: the process is terminated once it has used this many CPU seconds, whoever is or is not watching."""
    try:
        import resource
        limit = int(seconds)
        resource.setrlimit(resource.RLIMIT_CPU, (limit, limit + 5))
    except Exception:
        pass


def _peak_rss_bytes() -> int:
    """This process's peak resident set (`ru_maxrss` is bytes on macOS and kilobytes elsewhere)."""
    try:
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value if sys.platform == "darwin" else value * 1024)
    except Exception:
        return 0


def main() -> int:
    k = float(sys.argv[1])
    cpu_seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
    # The protocol goes over the descriptor this process was started with as standard output. Whatever PeTTa, Prolog or
    # the chainer print goes to standard error instead, so nothing can corrupt a reply.
    channel = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    _watch_parent(os.getppid())
    if cpu_seconds > 0:
        _cpu_backstop(cpu_seconds)

    def send(message: dict) -> None:
        channel.write(json.dumps(message) + "\n")
        channel.flush()

    started = time.perf_counter()
    try:
        import platform
        from pettachainer import PeTTaChainer
        chainer = PeTTaChainer()
        chainer.set_evidence_confidence_k(k)
    except Exception as exc:  # the parent reports it; the tail of standard error has the rest
        send({"ready": False, "error": f"{exc.__class__.__name__}: {exc}"})
        return 1
    send({"ready": True, "k": k, "python": platform.python_version(), "load_seconds": time.perf_counter() - started,
          "pid": os.getpid(), "peak_rss_bytes": _peak_rss_bytes()})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        request = json.loads(line)
        began = time.perf_counter()
        try:
            chainer.kb = str(request["kb"])
            for predicate in request.get("complete") or ():
                chainer.set_complete_predicate(str(predicate))
            for atom in request.get("atoms") or ():
                chainer.add_atom(str(atom))
            steps = int(request.get("steps") or 100)
            results = [list(chainer.query(str(q), steps=steps, timeout_sec=0)) for q in request.get("queries") or ()]
            send({"id": request.get("id"), "ok": True, "results": results, "seconds": time.perf_counter() - began,
                  "peak_rss_bytes": _peak_rss_bytes()})
        except Exception as exc:
            send({"id": request.get("id"), "ok": False, "error": f"{exc.__class__.__name__}: {exc}"[:2000]})
    return 0


if __name__ == "__main__":
    sys.exit(main())

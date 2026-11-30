"""Full-KB execution canaries and the ETL guard against overwriting curated sources."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

import pytest

REPO = Path(__file__).resolve().parent.parent

from runtime_harness import require_runtime  # noqa: E402
import api as api_module  # noqa: E402  (conftest puts pln_chat on sys.path)

#: The query the re-test found broken first. It is also the cheapest end-to-end
#: exercise of the inference stack: patient -> markers -> deduction -> risk.
CANARY_QUERY = "!(predict-risk-patient &self Patient001)"

_CHILD = r"""
import json
import sys

sys.path.insert(0, sys.argv[4])
from runtime_harness import new_kb

paths, query, extra = json.loads(sys.argv[1]), sys.argv[2], sys.argv[3]
metta = new_kb(paths, extra)
result = metta.run(query)
if not result or not result[0]:
    print("EMPTY")
    raise SystemExit(3)
print("OK")
"""


def _run(query: str = CANARY_QUERY, extra: str = "",
         kb: Optional[list[Path]] = None) -> subprocess.CompletedProcess:
    """Load what the app loads for `query` (plus `extra`) and run it, out of process."""
    require_runtime()
    paths = api_module._runtime_kb_paths() if kb is None else kb
    return subprocess.run(
        [sys.executable, "-c", _CHILD, json.dumps([str(p) for p in paths]), query, extra,
         str(Path(__file__).resolve().parent)],
        capture_output=True, text=True, timeout=300,
    )


def _one_head_symbol(rows: int) -> str:
    """`rows` atoms, all under a SINGLE head symbol the KB has never seen."""
    return "\n".join(
        f"(ProbeSingleHead ProbeRow{i} ProbeValue{i})" for i in range(rows)
    )


# ── The regression the re-test reported ──────────────────────────────────────

def test_inference_runs_on_the_committed_kb():
    """The headline finding, asserted: this query must not crash a worker.

    Reported as a 500 for Patient001, Patient002 and Patient003 alike. If this
    fails, the personalized stack is down and no amount of endpoint polish
    substitutes for it.
    """
    done = _run()
    assert done.returncode == 0, (
        f"`{CANARY_QUERY}` did not survive the stack the app runs it in "
        f"(exit {done.returncode}).\n"
        f"stderr tail:\n{done.stderr[-2000:]}"
    )


@pytest.mark.parametrize(
    "query",
    [
        "!(predict-risk-patient &self Patient002)",
        "!(recommend-supplements-patient &self Patient001)",
        "!(match &self (PartOf $c GrimAge) $c)",
    ],
)
def test_the_other_reported_shapes_run(query):
    """Exercise risk, supplement ranking and retrieval against the full KB."""
    done = _run(query=query)
    assert done.returncode == 0, (
        f"`{query}` exited {done.returncode}.\nstderr tail:\n{done.stderr[-2000:]}"
    )


def test_risk_query_with_400_additional_facts():
    done = _run(extra=_one_head_symbol(400))
    assert done.returncode == 0, done.stderr[-2000:]


# ── Where generated files go ─────────────────────────────────────────────────

def _run_etl_in_scratch_tree(tmp_path: Path, out_dir: Optional[str]) -> subprocess.CompletedProcess:
    """Run a COPY of scripts/run_etl.sh as if `tmp_path / "root"` were the repo.

    The script resolves the repo root from its own location, so in a scratch tree a
    guard that fails to refuse runs the ETLs THERE (and fails at once: there is no
    data/ and PYTHON is `false`), never over the real root's committed layers.
    """
    root = tmp_path / "root"
    (root / "scripts").mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO / "scripts" / "run_etl.sh", root / "scripts" / "run_etl.sh")
    env = {k: v for k, v in os.environ.items() if k != "OUT_DIR"}
    env["PYTHON"] = "false"
    if out_dir is not None:
        env["OUT_DIR"] = out_dir
    return subprocess.run(
        ["bash", str(root / "scripts" / "run_etl.sh")],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=60,
    )


@pytest.mark.parametrize("out_dir", [".", "ROOT", "ROOT/", "scripts/.."])
def test_run_etl_refuses_to_write_into_the_repo_root(tmp_path, out_dir):
    """`OUT_DIR=.` was a documented invocation, and it is refused before anything is written.

    The root holds the curated layers: the NHANES reference ETL writes nhanes_reference.metta, the name
    of the committed rules file, and the code reads generated records from ./build.
    """
    if shutil.which("bash") is None:
        pytest.skip("bash is not available to run the script")
    root = tmp_path / "root"
    done = _run_etl_in_scratch_tree(tmp_path, out_dir.replace("ROOT", str(root)))
    assert done.returncode == 2, (out_dir, done.returncode, done.stderr[-1000:])
    assert "must not be the repo root" in done.stderr
    assert not list(root.glob("*.metta"))


@pytest.mark.parametrize("out_dir", [None, "OUTSIDE"])
def test_run_etl_lets_any_other_output_directory_through(tmp_path, out_dir):
    """The guard refuses the root and nothing else: the default ./build and a path
    outside the repo get past it (and then stop at the missing data archives)."""
    if shutil.which("bash") is None:
        pytest.skip("bash is not available to run the script")
    target = None if out_dir is None else str(tmp_path / "outside")
    done = _run_etl_in_scratch_tree(tmp_path, target)
    assert "must not be the repo root" not in done.stderr
    assert done.returncode not in (0, 2), (done.returncode, done.stderr[-1000:])
    made = (tmp_path / "root" / "build") if out_dir is None else (tmp_path / "outside")
    assert made.is_dir()

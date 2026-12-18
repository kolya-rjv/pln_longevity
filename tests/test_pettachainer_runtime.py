"""PeTTaChainer in a child process and the `pettachainer` truth-value policy (core/pettachainer_runtime.py; item F4).

What is pinned without PeTTaChainer (these always run):

* the guard: with no install, or one at another commit, the policy is refused with a sentence that names the fix
  (`TvPolicyUnavailable`), and `POST /atlas/rank`'s validation answers 503 `tv_policy_unavailable`;
* it is opt-in everywhere: not the default, not one of `REQUEST_POLICIES` or `POLICY_NAMES` (so not in the Atlas tab's
  dropdown, which offers exactly `REQUEST_POLICIES`), and the HTTP model accepts the name;
* what the chainer is told: a link is a one-sided rule unless it states its "without" side; names are generated; a
  result is remembered; nothing but numbers reaches the text;
* the child's life: a call that does not answer in time gets the process killed, and the runtime then fails at once
  rather than starting another; a child that dies is reported; a refused knowledge base leaves the process usable; the
  process is replaced after `recycle_after` knowledge bases; the service's environment does not reach it.
  (These use a stand-in driver run by this interpreter, so the deadline is tested without the chainer.)
* the report: docs/pettachainer_spike/IN_RUNTIME.md is what the stored results give.

With PeTTaChainer installed (`bash scripts/setup_pettachainer.sh`; skipped otherwise), the comparison itself: the
spike's four cases, and every route and both sides of the rosuvastatin and rapamycin pages, agree with the Python port
(`beta_variance`) to six decimals at k = 800 and k = 1; and the one known difference is as documented.

    pytest tests/test_pettachainer_runtime.py -q
"""
from __future__ import annotations

import json
import os
import sys
import textwrap
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
for _p in (str(REPO), str(REPO / "pln_chat")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core import atlas_ranker as ar  # noqa: E402
from core import atlas_tv  # noqa: E402
from core import pettachainer_runtime as pcr  # noqa: E402
from core import tv_policy as tvp  # noqa: E402

ROUTE = [(0.5, 0.70), (0.5, 0.75)]
REQUEST = {"disease": "CardiovascularDisease", "sex": "M", "pc_groups": ["PC1M"]}

needs_chainer = pytest.mark.skipif(not pcr.installed(), reason="PeTTaChainer is not installed (scripts/setup_pettachainer.sh)")


# ══════════════════════════════ the guard ═══════════════════════════════════════

def test_without_an_install_the_policy_is_refused_and_says_what_to_run(monkeypatch, tmp_path):
    monkeypatch.setattr(pcr, "HOME", tmp_path / "nothing_here")
    assert not pcr.installed() and "setup_pettachainer.sh" in pcr.install_problem()
    with pytest.raises(tvp.TvPolicyUnavailable, match="not installed.*setup_pettachainer.sh"):
        tvp.get_policy("pettachainer")
    with pytest.raises(tvp.TvPolicyUnavailable):
        tvp.value_route(ROUTE, "pettachainer", k=1)
    # a refusal, never a quiet fall back to the port
    assert issubclass(tvp.TvPolicyUnavailable, tvp.TvPolicyError)


def test_a_request_for_it_without_an_install_is_a_503_not_a_port(monkeypatch, tmp_path):
    monkeypatch.setattr(pcr, "HOME", tmp_path / "nothing_here")
    with pytest.raises(ar.AtlasError) as raised:
        ar.AtlasRequest.from_dict({**REQUEST, "tv_policy": "pettachainer"}).validate()
    assert raised.value.status == 503 and raised.value.code == "tv_policy_unavailable"
    assert "setup_pettachainer.sh" in raised.value.message
    # the other refusals are what they were
    with pytest.raises(ar.AtlasError) as raised:
        ar.AtlasRequest.from_dict({**REQUEST, "tv_policy": "nonsense"}).validate()
    assert raised.value.status == 422 and raised.value.code == "invalid_tv_policy"
    ar.AtlasRequest.from_dict({**REQUEST, "tv_policy": "beta_variance", "tv_k": 1}).validate()
    ar.AtlasRequest.from_dict(REQUEST).validate()


def _fake_install(home: Path, chainer_sha: str | None = None, petta_sha: str | None = None, marker: bool = True) -> Path:
    """A directory that passes `install_problem`: the files it looks for, at the pinned commits unless told otherwise.
    Its `python` is this interpreter."""
    pins = pcr.read_pins()
    chainer, petta = home / "repos" / "PeTTaChainer", home / "PeTTa"
    (chainer / "pettachainer").mkdir(parents=True)
    (chainer / "pettachainer" / "pettachainer.py").write_text("")
    (chainer / ".venv" / "bin").mkdir(parents=True)
    os.symlink(sys.executable, chainer / ".venv" / "bin" / "python")
    for checkout, sha in ((chainer, chainer_sha or pins["PETTACHAINER_SHA"]), (petta, petta_sha or pins["PETTACHAINER_PETTA_SHA"])):
        (checkout / ".git").mkdir(parents=True)
        (checkout / ".git" / "HEAD").write_text(sha + "\n")
    if marker:
        (home / "INSTALLED").write_text("PETTACHAINER_SHA=x\n")
    return home


def test_an_install_at_another_commit_or_an_unfinished_one_is_refused(tmp_path):
    assert pcr.install_problem(_fake_install(tmp_path / "ok")) is None
    wrong = pcr.install_problem(_fake_install(tmp_path / "chainer", chainer_sha="0" * 40))
    assert "PeTTaChainer" in wrong and "000000000000" in wrong and "pinned" in wrong
    wrong = pcr.install_problem(_fake_install(tmp_path / "petta", petta_sha="1" * 40))
    assert "its PeTTa" in wrong and "111111111111" in wrong
    assert "did not finish" in pcr.install_problem(_fake_install(tmp_path / "half", marker=False))
    with pytest.raises(tvp.TvPolicyUnavailable, match="pinned"):
        tvp.get_policy("pettachainer", home=tmp_path / "chainer")


def test_the_pins_are_two_full_commits_and_never_our_own_engine():
    pins = pcr.read_pins()
    for key in ("PETTACHAINER_SHA", "PETTACHAINER_PETTA_SHA"):
        assert len(pins[key]) == 40 and set(pins[key]) <= set("0123456789abcdef")
    ours = next(line.split("=", 1)[1].strip() for line in (REPO / "scripts" / "setup_petta.sh").read_text().splitlines()
                if line.startswith("PETTA_SHA="))
    assert pins["PETTACHAINER_PETTA_SHA"] != ours                      # two engines, two checkouts
    setup = (REPO / "scripts" / "setup_pettachainer.sh").read_text()
    assert "pettachainer.pins" in setup and '"$ROOT/.petta"' in setup  # it refuses to install into our engine's directory


# ══════════════════════════════ opt-in everywhere ═══════════════════════════════

def test_it_is_never_a_default_and_the_tab_does_not_offer_it():
    assert tvp.DEFAULT_POLICY == "legacy" and ar.AtlasRequest.from_dict(REQUEST).tv_policy == "legacy"
    assert tvp.ENGINE_POLICIES == ("pettachainer",)
    assert "pettachainer" not in tvp.REQUEST_POLICIES and "pettachainer" not in tvp.POLICY_NAMES
    # the Atlas tab's dropdown is this table (tests/test_atlas_explain.py pins it to REQUEST_POLICIES)
    tab = (REPO / "pln_chat" / "atlas_tab.py").read_text(encoding="utf-8")
    block = tab[tab.index("POLICIES = {"):tab.index("DEFAULT_POLICY_LABEL")]
    assert '"beta_variance"' in block and "pettachainer" not in block
    # nothing imports the runtime unless the name is asked for
    source = (REPO / "pln_chat" / "core" / "tv_policy.py").read_text(encoding="utf-8")
    assert source.count("pettachainer_runtime import") == 1 and "\nfrom core.pettachainer_runtime" not in source
    assert "import janus" not in (REPO / "pln_chat" / "core" / "pettachainer_runtime.py").read_text(encoding="utf-8")


def test_the_http_model_accepts_the_name_and_keeps_the_default():
    api = (REPO / "pln_chat" / "api.py").read_text(encoding="utf-8")
    line = next(l for l in api.splitlines() if l.strip().startswith("tv_policy: Literal["))
    assert '"pettachainer"' in line and line.strip().startswith('tv_policy: Literal["legacy"')
    after = api[api.index(line):][:200]
    assert 'default="legacy"' in after


# ══════════════════════════════ what the chainer is told ════════════════════════

class _Recorder:
    """Stands in for the runtime: keeps what it was asked and answers with fixed truth values."""

    def __init__(self, k: float = 800.0) -> None:
        self.k, self.asked, self.stats, self.failure = k, [], {"calls": 0}, None

    def ask(self, atoms, queries, **kwargs):
        self.asked.append({"atoms": list(atoms), "queries": list(queries), **kwargs})
        return [{"proof": f"(by l{i})", "how": "by", "strength": 0.25 + i / 10, "confidence": 0.5} for i, _ in enumerate(queries, 1)]

    def close(self):
        self.asked.append("closed")


def test_a_link_is_a_one_sided_rule_unless_it_states_its_without_side():
    rec = _Recorder()
    policy = tvp.get_policy("pettachainer", runtime=rec)
    value = policy.route([(0.5, 0.70), tvp.Rule((0.5, 0.75), (0.02, 1.0), source="a trial")])
    asked = rec.asked[0]
    assert asked["atoms"] == ["(: premise (S0) (STV 1.0 1.0))",
                              "(: l1 (Implication (S0) (S1)) (STV 0.5 0.7))",
                              "(: l2 (Implication (S1) (S2)) (CTV (STV 0.5 0.75) (STV 0.02 1.0)))"]
    assert asked["queries"] == ["(: $prf (S1) $tv)", "(: $prf (S2) $tv)"] and asked["complete"] == []
    assert value.tv == (0.45, 0.5) and value.policy == "pettachainer(k=800)" and value.hops == 2
    assert [s["without"] for s in value.steps] == [None, [0.02, 1.0]] and value.steps[1]["without_source"] == "a trial"
    assert value.detail == {"two_sided_links": 1, "proof": "(by l2)"}
    # the same route again is not asked again
    assert policy.route([(0.5, 0.70), tvp.Rule((0.5, 0.75), (0.02, 1.0))]) is value and len(rec.asked) == 1
    # a policy-wide "without" side is written on every rule; `complete` declares every conclusion
    rec2 = _Recorder(k=1.0)
    stated = tvp.get_policy("pettachainer", k=1, without=(0.1, 0.4), complete=True, runtime=rec2)
    stated.route(ROUTE, premise=(0.9, 0.5))
    assert rec2.asked[0]["atoms"][0] == "(: premise (S0) (STV 0.9 0.5))"
    assert rec2.asked[0]["atoms"][1].endswith("(CTV (STV 0.5 0.7) (STV 0.1 0.4)))") and rec2.asked[0]["complete"] == ["S1", "S2"]


def test_a_revision_is_two_facts_on_one_statement_and_closing_stops_the_process():
    rec = _Recorder()
    policy = tvp.get_policy("pettachainer", runtime=rec)
    merged = policy.revise((0.0, 0.9), tvp.Valuation(0.1304, 0.9, "x"))
    assert rec.asked[0]["atoms"] == ["(: a (S) (STV 0.0 0.9))", "(: b (S) (STV 0.1304 0.9))"]
    assert rec.asked[0]["queries"] == ["(: $prf (S) $tv)"] and merged.tv == (0.35, 0.5)
    policy.combine([(0.1, 0.2), (0.3, 0.4), (0.5, 0.6)])
    assert len(rec.asked) == 3                                    # a fold of pairwise revisions
    policy.close()
    assert rec.asked[-1] == "closed"
    info = policy.describe()
    assert info["name"] == "pettachainer" and info["k"] == 800.0 and info["k_is_fixed"] is False
    assert info["parameters"]["pettachainer_commit"] == pcr.read_pins()["PETTACHAINER_SHA"]
    assert "not stated" in info["without"]["meaning"]


def test_k_is_one_setting_for_a_process_and_only_numbers_reach_the_text():
    with pytest.raises(tvp.TvPolicyError, match="k = 800"):
        tvp.get_policy("pettachainer", k=1, runtime=_Recorder(k=800.0))
    with pytest.raises(tvp.TvPolicyError):
        tvp.get_policy("pettachainer", runtime=_Recorder()).route([("0.5) (evil", 0.5)])
    for bad in ((float("nan"), 0.5), (1.5, 0.5), (0.5, -0.1)):
        with pytest.raises(pcr.PettaChainerError):
            pcr.format_stv(bad)
    assert pcr.format_stv((0.1, 1)) == "(STV 0.1 1.0)"


def test_the_chainers_answer_is_read_as_proof_and_truth_value():
    answer = pcr.parse_answer("(: (merge/revision (by l2 (by l1 premise)) b) (S) (STV 0.0652 0.9473684210526316))")
    assert answer == {"proof": "(merge/revision (by l2 (by l1 premise)) b)", "how": "merge/revision", "strength": 0.0652,
                      "confidence": 0.9473684210526316}
    assert pcr.parse_answer("(: paper1 (S) (STV 1 0.5))")["how"] == "stored"
    for bad in ("(: p (S) (CTV (STV 0.1 0.2) (STV 0.3 0.4)))", "(STV 0.1 0.2)", "(: p (S) (STV 0.1"):
        with pytest.raises(pcr.PettaChainerError):
            pcr.parse_answer(bad)


# ══════════════════════════════ the child's life (a stand-in driver) ════════════

_STAND_IN = textwrap.dedent('''
    import json, os, sys, time
    out = os.fdopen(os.dup(1), "w")
    def send(m): out.write(json.dumps(m) + "\\n"); out.flush()
    mode = os.environ.get("STAND_IN", "")
    print("the chainer says something on standard error", file=sys.stderr, flush=True)
    send({"ready": True, "k": float(sys.argv[1]), "python": "stand-in", "load_seconds": 0.0, "pid": os.getpid(),
          "peak_rss_bytes": 1048576, "env": sorted(os.environ)})
    for line in sys.stdin:
        r = json.loads(line)
        atoms = r["atoms"]
        if any("hang" in a for a in atoms): time.sleep(60)
        if any("die" in a for a in atoms): os._exit(9)
        if any("refuse" in a for a in atoms): send({"id": r["id"], "ok": False, "error": "ValueError: Invalid PLN statement"}); continue
        send({"id": r["id"], "ok": True, "seconds": 0.0, "peak_rss_bytes": 2097152,
              "results": [[] if "none" in q else ["(: (by l1 premise) (S1) (STV 0.5 0.7))"] for q in r["queries"]]
                         + [[str(os.getpid())]]})
''')


@pytest.fixture
def stand_in(monkeypatch, tmp_path):
    """A runtime factory whose child is the stand-in driver, run by this interpreter, in a directory that passes the
    install check."""
    driver = tmp_path / "stand_in_driver.py"
    driver.write_text(_STAND_IN)
    monkeypatch.setattr(pcr, "DRIVER", driver)
    home = _fake_install(tmp_path / "home")
    made = []

    def make(**kwargs):
        rt = pcr.PettaChainerRuntime(800.0, home, **{"call_deadline_s": 5.0, "start_deadline_s": 20.0, **kwargs})
        made.append(rt)
        return rt
    yield make
    for rt in made:
        rt.close()


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def test_a_call_past_its_deadline_kills_the_child_and_the_runtime_stays_failed(stand_in):
    rt = stand_in(call_deadline_s=0.5)
    assert rt.run(["(: premise (S0) (STV 1.0 1.0))"], ["q"])[0] == ["(: (by l1 premise) (S1) (STV 0.5 0.7))"]
    pid = rt.stats["pid"]
    assert _alive(pid) and rt.failure is None
    began = time.monotonic()
    with pytest.raises(pcr.PettaChainerError, match="did not answer within") as raised:
        rt.run(["(: hang (S0) (STV 1.0 1.0))"], ["q"])
    assert raised.value.kind == "timeout" and time.monotonic() - began < 5.0
    assert "something on standard error" in str(raised.value)          # the tail of what the child printed
    for _ in range(50):
        if not _alive(pid):
            break
        time.sleep(0.1)
    assert not _alive(pid)                                             # killed, not left running
    # every later call fails at once with the same error: one stuck query costs one deadline, not one per route
    began = time.monotonic()
    with pytest.raises(pcr.PettaChainerError) as again:
        rt.run(["(: premise (S0) (STV 1.0 1.0))"], ["q"])
    assert again.value is rt.failure and again.value.kind == "timeout" and time.monotonic() - began < 0.2
    assert rt.stats["processes"] == 1


def test_a_child_that_dies_is_a_crash_and_a_refused_knowledge_base_is_not(stand_in):
    rt = stand_in()
    with pytest.raises(pcr.PettaChainerError, match="refused the statements.*Invalid PLN") as raised:
        rt.run(["(: refuse (S0) (STV 1.0 1.0))"], ["q"])
    assert raised.value.kind == "query" and rt.failure is None
    assert rt.run(["(: premise (S0) (STV 1.0 1.0))"], ["q"])           # the same process answers the next one
    with pytest.raises(pcr.PettaChainerError, match="ended .status") as raised:
        rt.run(["(: die (S0) (STV 1.0 1.0))"], ["q"])
    assert raised.value.kind == "crash" and rt.failure is raised.value
    # a query with no single answer is refused by `ask`, with the query named; the process is not at fault
    rt2 = stand_in()
    assert rt2.ask([], ["(: $prf (S1) $tv)"]) == [{"proof": "(by l1 premise)", "how": "by", "strength": 0.5, "confidence": 0.7}]
    with pytest.raises(pcr.PettaChainerError, match=r"gave 0 answers to \(: \$prf \(none\) \$tv\)") as raised:
        rt2.ask([], ["(: $prf (none) $tv)"])
    assert raised.value.kind == "query" and rt2.failure is None


def test_the_child_is_replaced_after_recycle_after_knowledge_bases_and_closing_ends_it(stand_in):
    rt = stand_in(recycle_after=2)
    pids = [rt.run(["(: premise (S0) (STV 1.0 1.0))"], [])[0][0] for _ in range(5)]
    assert pids[0] == pids[1] != pids[2] == pids[3] != pids[4] and rt.stats["processes"] == 3
    assert rt.stats["calls"] == 5 and rt.stats["peak_rss_mb"] == 2.0
    last = int(pids[4])
    rt.close()
    for _ in range(50):
        if not _alive(last):
            break
        time.sleep(0.1)
    assert not _alive(last)


def test_the_budget_of_one_policy_is_enforced_and_the_services_environment_stays_out(stand_in, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "not-for-the-child")
    rt = stand_in(budget_s=30.0)
    rt.run(["(: premise (S0) (STV 1.0 1.0))"], [])
    rt.stats["wall_seconds"] = 31.0                                    # as if the calls so far had taken that long
    with pytest.raises(pcr.PettaChainerError, match="budget of 30 s") as raised:
        rt.run(["(: premise (S0) (STV 1.0 1.0))"], [])
    assert raised.value.kind == "timeout" and rt.failure is raised.value
    # what the child was given: the allowlist and the places it may write, nothing else of ours
    rt2 = stand_in()
    rt2.run([], [])
    env = set(rt2.hello["env"])
    assert "OPENAI_API_KEY" not in env and {"PETTA_LOAD_CACHE", "HOME"} <= env
    assert env <= set(pcr.CHILD_ENV_KEEP) | {"PETTA_LOAD_CACHE", "HOME", "XDG_CACHE_HOME", "PYTHONDONTWRITEBYTECODE",
                                             "PYTHONUNBUFFERED", "__CF_USER_TEXT_ENCODING", "LC_CTYPE"}


def test_a_failed_chainer_fails_the_request_rather_than_returning_half_a_ranking():
    source = (REPO / "pln_chat" / "core" / "atlas_ranker.py").read_text(encoding="utf-8")
    assert '"tv_policy_failed"' in source and '"tv_policy_unavailable"' in source
    # the per-item path: a query the chainer refuses is that item's error, as for any other policy
    class Refusing(_Recorder):
        def ask(self, atoms, queries, **kwargs):
            raise pcr.PettaChainerError("PeTTaChainer refused the statements: no", kind="query")
    item = {"name": "X", "rank": 1, "score": 0.1, "section": "s", "routes": [
        {"nodes": ["X", "D"], "sign": "Neg", "kind": "trial", "hops": 1, "stamp": [1], "units": [1], "strength": 0.5,
         "confidence": 0.5, "evidence": [{"strength": 0.5, "confidence": 0.5}]}]}
    result = atlas_tv.revalue_response({"items": [item]}, tvp.get_policy("pettachainer", runtime=Refusing()))
    assert result["errors"] == [{"name": "X", "error": "PeTTaChainer refused the statements: no"}] and result["order"] == []


# ══════════════════════════════ the report ══════════════════════════════════════

def test_the_report_is_what_the_stored_results_give():
    from scripts.atlas.eval import pettachainer_in_runtime as cmp
    from scripts.atlas.eval.pettachainer_in_runtime_report import render
    results = json.loads(cmp.RESULTS.read_text(encoding="utf-8"))
    assert results["schema"] == cmp.SCHEMA and results["pins"] == pcr.read_pins()
    assert cmp.REPORT.read_text(encoding="utf-8") == render(results)
    # what the report says about agreement is what the stored rows hold
    rows = results["spike"] + [r for name in ("rosuvastatin", "rapamycin") for k in ("800", "1") for r in results[name][k]["rows"]]
    assert len(results["spike"]) == 10 and all(r["difference"] <= cmp.TOLERANCE for r in rows)
    assert all(r["saved_difference"] <= cmp.TOLERANCE for r in rows if "saved" in r)
    differing = [r for r in results["probes"] if r["difference"] > cmp.TOLERANCE]
    assert differing and all(r["port"][1] == 1.0 and r["chainer"][1] == 0.9999 for r in differing)
    for request in results["request"]:
        assert request["over_tolerance"] == 0 and request["same_order"] and request["errors"] == {"port": 0, "chainer": 0}


# ══════════════════════════════ with PeTTaChainer installed ═════════════════════

@pytest.fixture(scope="module", params=[800, 1])
def both(request):
    """(k, the real chainer's policy, the port) with one chainer process per k for the module."""
    k = request.param
    real = tvp.get_policy("pettachainer", k=float(k))
    yield k, real, tvp.get_policy("beta_variance", k=float(k))
    real.close()


def _same(a, b, places: int = 6) -> bool:
    (s1, c1), (s2, c2) = (a.tv if isinstance(a, tvp.Valuation) else a), (b.tv if isinstance(b, tvp.Valuation) else b)
    return abs(s1 - s2) <= 0.5 * 10 ** -places and abs(c1 - c2) <= 0.5 * 10 ** -places


@needs_chainer
def test_the_spikes_four_cases_agree_with_the_port_to_six_decimals(both):
    k, real, port = both
    reference = {800: (0.5, 0.013537), 1: (0.5, 0.810417)}[k]              # docs/pettachainer_spike/RESULTS.md
    one_sided = real.route(ROUTE)
    assert _same(one_sided, port.route(ROUTE)) and _same(one_sided, reference)
    assert one_sided.detail["proof"] == "(by l2 (by l1 premise))" and one_sided.steps[0]["proof"] == "(by l1 premise)"
    two_sided = [tvp.Rule((0.5, 0.70), (0.02, 1.0)), tvp.Rule((0.5, 0.75), (0.02, 1.0))]
    assert _same(real.route(two_sided), port.route(two_sided))
    assert _same(real.route(two_sided), {800: (0.26, 0.808669), 1: (0.26, 0.804613)}[k])
    c = tvp.count_to_confidence(8901.0, float(k))
    trial = [tvp.Rule((142 / 8901, c), (251 / 8901, c))]
    assert _same(real.route(trial), port.route(trial)) and _same(real.route(trial), (142 / 8901, c))
    assert _same(real.route(trial, (0.0, 1.0)), port.route(trial, (0.0, 1.0)))
    assert _same(real.route(trial, (0.0, 1.0)), (251 / 8901, c))
    merged = real.revise((0.0, 0.90), (0.1304, 0.90))
    assert _same(merged, port.revise((0.0, 0.90), (0.1304, 0.90))) and _same(merged, (0.0652, 18 / 19))
    assert merged.detail["proof"].startswith("(merge/revision")


@needs_chainer
@pytest.mark.parametrize("page", ["rosuvastatin", "rapamycin"])
def test_a_pages_routes_and_both_sides_agree_with_the_port_to_six_decimals(both, page):
    k, real, port = both
    item = json.loads((REPO / "docs" / "pln_examples" / "recorded" / f"{page}.json").read_text(encoding="utf-8"))["item"]
    for table in (None, atlas_tv.load_two_sided()):
        mine, theirs = atlas_tv.revalue_item(item, real, table), atlas_tv.revalue_item(item, port, table)
        routes = lambda block: block["routes"] + (block.get("animal_lifespan") or {}).get("routes", [])  # noqa: E731
        assert len(routes(mine)) == len(routes(theirs)) > 0
        for a, b in zip(routes(mine), routes(theirs)):
            assert a["nodes"] == b["nodes"] and _same((a["strength"], a["confidence"]), (b["strength"], b["confidence"]))
        for side in ("protective", "harmful"):
            assert (mine[side] is None) == (theirs[side] is None)
            if mine[side] is None:
                continue
            assert mine[side]["read_out"] == theirs[side]["read_out"]
            pairs = [(mine[side], theirs[side])] + [(mine[side][key], theirs[side][key]) for key in ("best_route", "revision")]
            for a, b in pairs:
                assert _same((a["strength"], a["confidence"]), (b["strength"], b["confidence"]))
        assert abs(mine["score"] - theirs["score"]) <= 5e-7 and mine["policy"] == f"pettachainer(k={k})"


@needs_chainer
def test_the_one_difference_a_computed_certainty_comes_back_as_0_9999(both):
    k, real, port = both
    # two certain values revised, and a certain rule from a certain premise: the port says confidence 1, the chainer
    # reports a computed point at 0.9999 (its `public-tv`); a stored 1.0 that is only read is left alone
    assert port.revise((0.3, 1.0), (0.6, 1.0)).tv == pytest.approx((0.45, 1.0))
    assert real.revise((0.3, 1.0), (0.6, 1.0)).tv == pytest.approx((0.45, 0.9999))
    assert port.route([(0.6, 1.0)]).tv == (0.6, 1.0) and real.route([(0.6, 1.0)]).tv == (0.6, 0.9999)
    assert _same(real.revise((0.3, 1.0), (0.6, 0.9)), port.revise((0.3, 1.0), (0.6, 0.9)))
    # declaring every conclusion complete is the port with the "without" side centred on 0 at no evidence
    complete = tvp.get_policy("pettachainer", k=float(k), complete=True, runtime=real.runtime)
    assert _same(complete.route(ROUTE), tvp.get_policy("beta_variance", k=float(k), without=(0.0, 0.0)).route(ROUTE))
    assert complete.route(ROUTE).strength == pytest.approx(0.25)

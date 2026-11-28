"""One function that reaches the ranker: a Python call, the HTTP route, or the fixture stand-in.

    get_ranking(request, mode="python" | "http" | "fixture", url=..., tier_overrides=...)

python  imports pln_chat.core.atlas_ranker (workstream C) and calls the first of ENTRY_POINTS it
        finds with the request dict. `tier_overrides` is passed as a keyword only when the
        function accepts one; otherwise the perturbation checks report "unsupported".
http    POSTs the request as JSON to `url` (default http://127.0.0.1:8000/atlas/rank). The contract
        has no field for a tier override, so perturbation is unsupported over HTTP.
fixture the stand-in in fixtures/fixture_ranker.py (dry runs and tests only).
"""
from __future__ import annotations

import importlib
import inspect
import json
import sys
import urllib.request

from .common import REPO

ENTRY_POINTS = ("rank", "rank_request", "atlas_rank", "rank_atlas")
DEFAULT_URL = "http://127.0.0.1:8000/atlas/rank"


class TierOverrideUnsupported(RuntimeError):
    """The ranker reached cannot take a tier-confidence override."""


def _python_entry():
    for p in (str(REPO), str(REPO / "pln_chat")):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        mod = importlib.import_module("pln_chat.core.atlas_ranker")
    except ModuleNotFoundError:
        mod = importlib.import_module("core.atlas_ranker")
    for name in ENTRY_POINTS:
        fn = getattr(mod, name, None)
        if callable(fn):
            return fn
    raise AttributeError(f"pln_chat.core.atlas_ranker has none of {ENTRY_POINTS}")


def _accepts(fn, kw: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return kw in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _as_dict(result) -> dict:
    if isinstance(result, dict):
        return result
    for attr in ("model_dump", "dict", "to_dict"):
        if hasattr(result, attr):
            return getattr(result, attr)()
    raise TypeError(f"ranker returned {type(result).__name__}, expected a dict")


def get_ranking(request: dict, *, mode: str = "python", url: str | None = None,
                tier_overrides: dict | None = None, timeout: float = 600.0, headers: dict | None = None) -> dict:
    if mode == "fixture":
        from .fixtures.fixture_ranker import rank
        return rank(request, tier_overrides=tier_overrides)
    if mode == "python":
        fn = _python_entry()
        if tier_overrides:
            if not _accepts(fn, "tier_overrides"):
                raise TierOverrideUnsupported(f"{fn.__module__}.{fn.__name__} takes no tier_overrides")
            return _as_dict(fn(request, tier_overrides=tier_overrides))
        return _as_dict(fn(request))
    if mode == "http":
        if tier_overrides:
            raise TierOverrideUnsupported("the /atlas/rank contract has no tier-override field")
        req = urllib.request.Request(url or DEFAULT_URL, data=json.dumps(request).encode("utf-8"),
                                     headers={"Content-Type": "application/json", **(headers or {})}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    raise ValueError(f"unknown ranker mode {mode!r}")


REQUIRED_TOP = ("disease", "sex", "pc_groups", "relevant_mechanisms", "items", "lifestyle", "engine", "not_scored")
REQUIRED_ITEM = ("name", "rank", "score", "protective", "harmful", "routes", "approved", "animal_lifespan",
                 "evidence_kinds")


def validate_output(out: dict) -> list[str]:
    """Problems with a ranker response against the contract's output schema ([] = conforms)."""
    problems = [f"missing top-level field {k!r}" for k in REQUIRED_TOP if k not in out]
    names = set()
    for i, item in enumerate(out.get("items", []) or []):
        problems += [f"items[{i}] missing {k!r}" for k in REQUIRED_ITEM if k not in item]
        if item.get("name") in names:
            problems.append(f"items[{i}] duplicate name {item.get('name')!r}")
        names.add(item.get("name"))
        for j, r in enumerate(item.get("routes", []) or []):
            for k in ("nodes", "sign", "strength", "confidence", "evidence"):
                if k not in r:
                    problems.append(f"items[{i}].routes[{j}] missing {k!r}")
    ranks = [it.get("rank") for it in out.get("items", []) or []]
    if ranks and sorted(ranks) != list(range(1, len(ranks) + 1)):
        problems.append("item ranks are not 1..n")
    for ns in out.get("not_scored", []) or []:
        if "name" not in ns or "reason" not in ns:
            problems.append("not_scored entry without name / reason")
    return problems

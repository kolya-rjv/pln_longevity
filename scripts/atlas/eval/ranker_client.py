"""One function that reaches the ranker: a Python call, the HTTP route, or the fixture stand-in.

    get_ranking(request, mode="python" | "http" | "fixture", url=..., tier_overrides=...)

python  imports pln_chat.core.atlas_ranker (workstream C) and calls the first of ENTRY_POINTS it
        finds with the request dict. `tier_overrides` is passed as a keyword only when the
        function accepts one; otherwise the perturbation checks report "unsupported".
http    POSTs the request as JSON to `url` (default http://127.0.0.1:8000/atlas/rank). The contract
        has no field for a tier override, so perturbation is unsupported over HTTP.
fixture the stand-in in fixtures/fixture_ranker.py (dry runs and tests only).

A ranker that answers with a failure (AtlasError in Python, an HTTP error status over HTTP) raises
RankerError(status, code, message), so a run can record it per case instead of dying.
"""
from __future__ import annotations

import importlib
import inspect
import json
import sys
import urllib.error
import urllib.request

from .common import REPO

ENTRY_POINTS = ("rank", "rank_request", "atlas_rank", "rank_atlas")
DEFAULT_URL = "http://127.0.0.1:8000/atlas/rank"


class TierOverrideUnsupported(RuntimeError):
    """The ranker reached cannot take a tier-confidence override."""


class RankerError(RuntimeError):
    """The ranker answered with a failure (e.g. 503 atlas_kb_missing)."""

    def __init__(self, status, code: str, message: str):
        super().__init__(f"{status} {code}: {message}")
        self.status, self.code, self.message = status, code, message

    def as_dict(self) -> dict:
        return {"status": self.status, "code": self.code, "message": self.message}


def _call_python(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - only the ranker's own failures (status + code) are converted
        if hasattr(exc, "status") and hasattr(exc, "code"):
            raise RankerError(getattr(exc, "status"), str(getattr(exc, "code")),
                              str(getattr(exc, "message", None) or exc)) from exc
        raise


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
            return _as_dict(_call_python(fn, request, tier_overrides=tier_overrides))
        return _as_dict(_call_python(fn, request))
    if mode == "http":
        if tier_overrides:
            raise TierOverrideUnsupported("the /atlas/rank contract has no tier-override field")
        req = urllib.request.Request(url or DEFAULT_URL, data=json.dumps(request).encode("utf-8"),
                                     headers={"Content-Type": "application/json", **(headers or {})}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            try:
                detail = json.loads(body).get("detail", {})
            except ValueError:
                detail = {}
            detail = detail if isinstance(detail, dict) else {"message": str(detail)}
            raise RankerError(exc.code, str(detail.get("code") or detail.get("error") or "http_error"),
                              str(detail.get("message") or body[:300])) from exc
        except urllib.error.URLError as exc:
            raise RankerError(None, "unreachable", f"{url or DEFAULT_URL}: {exc.reason}") from exc
    raise ValueError(f"unknown ranker mode {mode!r}")


REQUIRED_TOP = ("disease", "sex", "pc_groups", "relevant_mechanisms", "items", "lifestyle", "engine", "not_scored")
REQUIRED_ITEM = ("name", "rank", "score", "protective", "harmful", "routes", "approved", "animal_lifespan",
                 "evidence_kinds")
REQUIRED_ENGINE = ("runtime", "chainer", "complete", "kb_version")
REQUIRED_ROUTE = ("nodes", "sign", "strength", "confidence", "evidence")
REQUIRED_EVIDENCE = ("from", "to", "source", "reference", "tier", "file")
SECTIONS = ("treatment", "investigational")
#: What validate_output checks, for the report's wording.
CHECKED_FIELDS = ("top-level " + ", ".join(REQUIRED_TOP), "engine " + ", ".join(REQUIRED_ENGINE) + " (and complete = true)",
                  "item " + ", ".join(REQUIRED_ITEM), "route " + ", ".join(REQUIRED_ROUTE),
                  "evidence " + ", ".join(REQUIRED_EVIDENCE), "ranks 1..n, unique names, not_scored name / reason")


def _route_problems(where: str, routes) -> list[str]:
    problems = []
    for j, r in enumerate(routes or []):
        problems += [f"{where}[{j}] missing {k!r}" for k in REQUIRED_ROUTE if k not in r]
        for m, ev in enumerate(r.get("evidence") or []):
            problems += [f"{where}[{j}].evidence[{m}] missing {k!r}" for k in REQUIRED_EVIDENCE
                         if not isinstance(ev, dict) or k not in ev]
    return problems


def validate_output(out: dict) -> list[str]:
    """Problems with a ranker response against the contract's output schema ([] = conforms): the fields
    in CHECKED_FIELDS. Extra fields are allowed and not checked (e.g. a side's best single route beside
    its revised conclusion), so a richer read-out does not count as a problem."""
    problems = [f"missing top-level field {k!r}" for k in REQUIRED_TOP if k not in out]
    engine = out.get("engine")
    if isinstance(engine, dict):
        problems += [f"engine missing {k!r}" for k in REQUIRED_ENGINE if k not in engine]
        if engine.get("complete") is False:
            problems.append("engine.complete is false (some derivation did not finish)")
    elif "engine" in out:
        problems.append("engine is not an object")
    names = set()
    for i, item in enumerate(out.get("items", []) or []):
        problems += [f"items[{i}] missing {k!r}" for k in REQUIRED_ITEM if k not in item]
        if item.get("name") in names:
            problems.append(f"items[{i}] duplicate name {item.get('name')!r}")
        names.add(item.get("name"))
        for side in ("protective", "harmful"):
            if item.get(side) is not None and not isinstance(item.get(side), dict):
                problems.append(f"items[{i}].{side} is neither null nor an object")
        if "section" in item and item["section"] not in SECTIONS:
            problems.append(f"items[{i}].section {item['section']!r} is not one of {SECTIONS}")
        problems += _route_problems(f"items[{i}].routes", item.get("routes"))
        animal = item.get("animal_lifespan")
        if isinstance(animal, dict):
            problems += _route_problems(f"items[{i}].animal_lifespan.routes", animal.get("routes"))
    ranks = [it.get("rank") for it in out.get("items", []) or []]
    if ranks and sorted(ranks) != list(range(1, len(ranks) + 1)):
        problems.append("item ranks are not 1..n")
    for ns in out.get("not_scored", []) or []:
        if "name" not in ns or "reason" not in ns:
            problems.append("not_scored entry without name / reason")
    return problems

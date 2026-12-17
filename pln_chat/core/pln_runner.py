"""Execute queries against the complete application knowledge base on PeTTa."""
from __future__ import annotations

import contextvars
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from config import ONTOLOGY_DIR, PLN_QUERY_TIMEOUT_SECONDS
from core import pln_chainer, pln_trace
from core.metta_runtime import MettaRuntimeError, get_runtime
from core.knowledge_base import full_kb_paths, unique_fact_blocks

# Required inputs for Atlas. Explicit file lists are isolated snapshots for
# fixtures and held-out evaluations. Service requests add the complete KB.
ATLAS_CORE_FILES: tuple[str, ...] = (
    "system_types.metta",
    "logical_predicates.metta",
    "epistemic_calibration.metta",
    "species_taxonomy.metta",
    "pln_deduction.metta",
    "drugage_calibration.metta",
)
ATLAS_DATA_FILES: tuple[str, ...] = (
    "atlas_linage2_pc.metta",
    "atlas_pathways.metta",
    "atlas_compounds_cvd.metta",
    "atlas_biomarkers_cvd.metta",
    # every other LinAge2 risk area's pool and compound evidence (scripts/atlas/build_risk_pools.py), by the same rules
    "atlas_compounds_risks.metta",
)
ATLAS_RANKING_FILE: str = "atlas_ranking.metta"


def atlas_stack(data_dir: Optional[Path] = None) -> list[Path]:
    """The atlas stack in load order: the core files, the data files (from `data_dir`, default the repository root), and
    the read-out rule last."""
    base = Path(data_dir) if data_dir is not None else ONTOLOGY_DIR
    return ([ONTOLOGY_DIR / f for f in ATLAS_CORE_FILES] + [base / f for f in ATLAS_DATA_FILES]
            + [ONTOLOGY_DIR / ATLAS_RANKING_FILE])


ATLAS_STACK: list[Path] = atlas_stack()


@dataclass
class PLNAtomResult:
    atom: str
    stv: Optional[dict] = None   # {"strength": float, "confidence": float}
    #: Which `!` expression of the program produced this atom (0-based), when the
    #: runtime knows. Lets a program run in pieces be put back in program order.
    expr_index: Optional[int] = None


@dataclass
class PLNRunResult:
    status: str                              # "ok" | "empty" | "error"
    results: list[PLNAtomResult] = field(default_factory=list)
    query_time_ms: int = 0
    mode: str = "runtime"                    # public response field
    error: Optional[str] = None
    #: Machine-readable failure class when status == "error", so the HTTP layer
    #: can pick a status code without grepping the message.
    #:   runtime_unavailable — PeTTa could not start
    #:   runtime_error       — failed load, evaluation error, crash or deadline
    #:   refused_form       — PeTTa only: the program asked for something the PeTTa runtime does not run
    #:                          (a form outside its allowed set, a change to the space, a call by name); the
    #:                          caller's program is at fault, not the service
    #:   drugage_build_missing — build/drugage_etl.metta has not been generated
    error_code: Optional[str] = None
    #: Engine used by the runner. /health reports the configured runtime to API callers.
    runtime_name: Optional[str] = None
    #: The reasoning trace (core/pln_trace.py). Only under PLN_CHAINER=pln with PLN_TRACE on; None otherwise.
    trace: Optional[dict] = None

    @property
    def ok(self) -> bool:
        return self.status != "error"


@dataclass
class ScoredCompound:
    """One parsed `(scored <compound> <score> (signed <sign> (stv s c)))` tuple.

    The MeTTa ranking returns its whole sorted pool as ONE atom, which is why
    `confidence_threshold` never filtered anything: `_apply_threshold` reads the
    FIRST `(stv …)` in that string and then keeps or drops the entire ranking on
    that one number. Scoring each compound separately (see
    `run_drugage_ranking`) gives one atom per compound, and this dataclass is
    the structured form the HTTP layer returns.
    """
    compound: str
    score: float
    sign: str          # "Neg" = protective (lowers mortality) | "Pos" = harmful
    strength: float
    confidence: float
    atom: str

    @property
    def protective(self) -> bool:
        return self.sign == "Neg"

    @property
    def direction(self) -> str:
        """'protective' | 'harmful' | 'no_effect' — the sign in words.

        `sign` is the MeTTa Effect convention and has no zero: a row reporting
        0.0% lifespan change is `Neg` because it is not negative. Reading that
        straight out as "protective" put a contradiction inside one response —
        `direction: "protective"` next to a `score` of exactly 0.0 and a
        `semantics.zero_score` note saying that a 0.0 is a REPORTED NULL. The
        most consequential rows in the build are exactly these: the ITP nulls
        for metformin and resveratrol, at the highest confidence the KB gives.
        """
        if self.strength == 0.0:
            return "no_effect"
        return "protective" if self.protective else "harmful"

    def as_dict(self) -> dict:
        return {
            "compound": self.compound,
            "score": self.score,
            "sign": self.sign,
            "direction": self.direction,
            "strength": self.strength,
            "confidence": self.confidence,
            "atom": self.atom,
        }


_SCORED_RE = re.compile(
    r"\(scored\s+(?P<compound>\S+)\s+(?P<score>[-+\d.eE]+)\s+"
    r"\(signed\s+(?P<sign>Pos|Neg)\s+"
    r"\(stv\s+(?P<strength>[-+\d.eE]+)\s+(?P<confidence>[-+\d.eE]+)\)\)\)"
)


def parse_scored(atom: str) -> list[ScoredCompound]:
    """Every `(scored …)` tuple inside `atom` (one, or a whole ranked tuple)."""
    out: list[ScoredCompound] = []
    for m in _SCORED_RE.finditer(atom):
        try:
            out.append(ScoredCompound(
                compound=m.group("compound"),
                score=float(m.group("score")),
                sign=m.group("sign"),
                strength=float(m.group("strength")),
                confidence=float(m.group("confidence")),
                atom=m.group(0),
            ))
        except ValueError:   # a malformed number never breaks a ranking
            continue
    return out


# A collapsed MeTTa result (a ranking, a diagnosis, a tiered recommendation)
# arrives as ONE atom holding a TUPLE of sub-expressions, each with its own
# `(stv s c)`. `_stv_from_atom` reads only the FIRST one, so an atom-level
# filter keeps or drops the whole tuple on the leading entry's confidence —
# which is why `confidence_threshold` looked like a no-op on /drugage/rank and
# /query. When a threshold is actually requested we therefore descend one level
# and filter the ENTRIES, re-assembling the tuple so the atom's shape (and every
# caller that parses it) is unchanged.
def _split_top_level(atom: str) -> Optional[list[str]]:
    """Split `(a…) (b…) (c…)` wrapped in one outer pair of parens, else None."""
    text = atom.strip()
    if not (text.startswith("(") and text.endswith(")")):
        return None
    inner = text[1:-1].strip()
    if not inner.startswith("("):
        return None
    parts: list[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(inner):
        if ch == "(":
            if depth == 0:
                start = i
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                parts.append(inner[start:i + 1])
            elif depth < 0:
                return None
    if depth != 0:
        return None
    # Only a genuine tuple (>1 element, nothing but sub-expressions) qualifies.
    rebuilt = " ".join(parts)
    if len(parts) < 2 or rebuilt != " ".join(inner.split()):
        return None
    return parts


def _filter_tuple_entries(atom: str, threshold: float) -> Optional[str]:
    """Drop the sub-expressions below `threshold`.

    None means "nothing here survives" — either the atom is not a tuple (so its
    own failing STV is the verdict) or every entry failed.
    """
    parts = _split_top_level(atom)
    if parts is None:
        return None
    kept = []
    for part in parts:
        stv = _stv_from_atom(part)
        if stv is None or stv.get("confidence", 1.0) >= threshold:
            kept.append(part)
    if not kept:
        return None
    return "(" + " ".join(kept) + ")"


def _apply_threshold(results: list[PLNAtomResult], threshold: float) -> list[PLNAtomResult]:
    if threshold <= 0:
        return results
    kept: list[PLNAtomResult] = []
    for r in results:
        if r.stv is not None and r.stv.get("confidence", 1.0) >= threshold:
            kept.append(r)
            continue
        if r.stv is None:
            kept.append(r)
            continue
        # The atom's leading STV failed. Before discarding it, check whether it
        # is a collapsed tuple whose OTHER entries pass.
        filtered = _filter_tuple_entries(r.atom, threshold)
        if filtered is not None:
            kept.append(PLNAtomResult(atom=filtered, stv=_stv_from_atom(filtered)))
    return kept


# ── Runtime mode ─────────────────────────────────────────────────────

#: MeTTa results can use scientific notation (0.00001 -> 1e-05),
#: and `[\d.]+` cannot match an exponent or a sign. An unparsed truth value
#: reads as "no STV", which `_apply_threshold` treats as "keep unconditionally"
#: — so the lowest-confidence results were exactly the ones a confidence filter
#: could not remove.
_STV_RE = re.compile(
    r"\(stv\s+([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
    r"\s+([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\)"
)


def _stv_from_atom(atom_str: str) -> Optional[dict]:
    m = _STV_RE.search(atom_str)
    if m:
        return {"strength": float(m.group(1)), "confidence": float(m.group(2))}
    return None


def _iter_top_level_exprs(text: str):
    """Yield each top-level S-expression of a MeTTa program, in order.

    Character-level. It used to cut only at the end of a LINE whose parentheses
    balanced, so `!(a) !(b)` on one line was one "expression": `_normalize_query`
    put a `!` on the first only (the second was silently added to the space instead
    of evaluated), and the LinAge2 splitter could not separate the two. Now: several
    expressions on a line are several expressions; a `;` comment runs to the end of
    its line (outside a string) and is dropped; a parenthesis inside a "string" does
    not count; a `!` stays with the expression it prefixes; a bare top-level symbol
    is an expression of its own. Whitespace outside strings collapses to one space.
    """
    out: list[str] = []
    depth = 0
    in_str = escaped = False
    i, n = 0, len(text)

    def pending() -> str:
        return "".join(out).strip()

    while i < n:
        ch = text[i]
        if in_str:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == ";":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch in " \t\r\n":
            if depth > 0:
                if out and out[-1] != " ":
                    out.append(" ")
            elif pending() and pending() != "!":
                yield pending()
                out = []
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
        elif ch == "(":
            if depth == 0 and pending() and pending() != "!":
                yield pending()                      # a bare token glued to "("
                out = []
            depth += 1
            out.append(ch)
        elif ch == ")":
            out.append(ch)
            depth -= 1
            if depth <= 0:
                depth = 0
                yield pending()
                out = []
        else:
            out.append(ch)
        i += 1
    if pending():
        yield pending()


def split_top_level_exprs(text: str) -> list[str]:
    """Every top-level S-expression of a MeTTa program, in order (comments dropped)."""
    return list(_iter_top_level_exprs(text or ""))


def merge_run_results(
    parts: list[PLNRunResult],
    positions: Optional[list[list[int]]] = None,
) -> PLNRunResult:
    """One result for a program that ran as several pieces in different spaces.

    An error in any piece is the result: a half-answered program must not read as
    a complete one. Otherwise the atoms are joined in PROGRAM order when
    `positions` says where each piece's expressions sat in the original program
    (`positions[k][j]` = original index of piece k's j-th expression) and the
    runtime tagged its atoms with `expr_index`; atoms without a tag keep piece order.
    """
    if not parts:
        return PLNRunResult(status="empty", mode="runtime")
    for part in parts:
        if part.status == "error":
            return part
    keyed = []
    for k, part in enumerate(parts):
        for seq, r in enumerate(part.results):
            where = None
            if positions is not None and r.expr_index is not None \
                    and 0 <= r.expr_index < len(positions[k]):
                where = positions[k][r.expr_index]
            keyed.append(((where if where is not None else 10 ** 9 + k), k, seq, r))
    keyed.sort(key=lambda t: t[:3])
    results = [t[3] for t in keyed]
    return PLNRunResult(
        status="ok" if results else "empty",
        results=results,
        query_time_ms=sum(part.query_time_ms for part in parts),
        mode=parts[0].mode,
        runtime_name=parts[0].runtime_name,
        trace=pln_trace.merge_traces([part.trace for part in parts], positions),
    )


#: The absolute (time.monotonic) deadline a group of runs shares, or None. Set by run_query_parts so that
#: the parts of one program draw on ONE budget; read by _runtime_run. A context variable rather than an
#: argument because run_query's signature is patched by many callers and tests.
_SHARED_DEADLINE: contextvars.ContextVar[Optional[float]] = contextvars.ContextVar(
    "pln_shared_deadline", default=None)


def run_query_parts(parts: list[dict], confidence_threshold: float = 0.0) -> list[PLNRunResult]:
    """Run several PeTTa programs under a single request deadline.

    Each part supplies its query, optional additional KB files and injected
    atoms. Each runs in a fresh child with the remaining time budget.
    """
    budget = PLN_QUERY_TIMEOUT_SECONDS
    token = _SHARED_DEADLINE.set(time.monotonic() + budget if budget and budget > 0 else None)
    try:
        return [
            run_query(
                part["metta_query"],
                confidence_threshold=confidence_threshold,
                kb_files=part.get("kb_files"),
                extra_atoms=part.get("extra_atoms"),
            )
            for part in parts
        ]
    finally:
        _SHARED_DEADLINE.reset(token)


def _bang_expressions(metta_query: str) -> list[str]:
    """Each top-level expression of the query with a ! in front, so MeTTa evaluates it."""
    return [expr if expr.startswith("!") else "!" + expr for expr in _iter_top_level_exprs(metta_query)]


def _normalize_query(metta_query: str) -> str:
    """Prefix each top-level expression with ! so MeTTa evaluates it."""
    return "\n".join(_bang_expressions(metta_query))


def _remaining_deadline() -> Optional[float]:
    """Seconds left of the budget a group of runs shares (run_query_parts), None when there is none."""
    deadline = _SHARED_DEADLINE.get()
    return None if deadline is None else deadline - time.monotonic()


_RUNTIME_ERROR_CODES = {"refused": "refused_form", "unavailable": "runtime_unavailable"}


def _runtime_run(
    metta_query: str,
    confidence_threshold: float,
    kb_files: Optional[list[Path]],
    extra_atoms: Optional[str] = None,
) -> PLNRunResult:
    """Execute a query on PeTTa with the complete application KB.

    The knowledge base is loaded by concatenating every KB file's content into
    one shared space, then the query is run separately against it:

        <contents of kb_file_1>
        <contents of kb_file_2>
        ...
        !(match &self (, ...) $template)

    This is deliberately NOT `!(import! &self <stem>)` per file. Per-file imports
    put each module in its own space, so a `(match &self ...)` inside one file
    cannot see atoms defined in another (it returns empty silently), and module
    name resolution is order-dependent. One shared space avoids both problems.

    The runtime gets the KB text and the list of `!` expressions and returns the
    result atoms of each as strings; everything after that (the threshold, the
    PLNRunResult) happens here. A load error or a deadline that stops the PeTTa child is reported
    as status="error", error_code="runtime_error", with the runtime's message.

    Parameters
    ----------
    metta_query:
        One or more top-level MeTTa expressions (``!`` prefix optional —
        added automatically if absent).
    confidence_threshold:
        Filter out results whose STV confidence is below this value.
    kb_files:
        Ordered list of .metta knowledge-base files whose contents are loaded
        into the space before the query runs.
    """
    runtime_name: Optional[str] = None
    try:
        expressions = _bang_expressions(metta_query)
        if not expressions:
            return PLNRunResult(status="empty", mode="runtime")
        normalized = "\n".join(expressions)

        runtime = get_runtime()
        runtime_name = runtime.name
        kb_files = full_kb_paths(kb_files or ())
        kb_blocks = [path.read_text(encoding="utf-8") for path in kb_files]
        kb_names = [path.name for path in kb_files]
        if extra_atoms:
            kb_blocks.append(extra_atoms)
            kb_names.append("extra_atoms")
        kb_blocks = unique_fact_blocks(kb_blocks)
        kb_text = "\n".join(kb_blocks)

        # Log the query (and which KB files were loaded) for debugging. The KB
        # bodies are large and unchanging, so only their names are recorded.
        try:
            from config import LOGS_DIR
            LOGS_DIR.mkdir(parents=True, exist_ok=True)
            loaded = "\n".join(f";; loaded: {p.name}" for p in (kb_files or []))
            (LOGS_DIR / "last_query.metta").write_text(
                f"{loaded}\n\n{normalized}", encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass  # logging must never break query execution

        # ---- PLN_CHAINER=pln (core/pln_chainer.py; opt-in, needs PeTTa): `infer`/`explain` are answered by
        # patham9's PLN. The legacy equations are filtered out of the text, the equations that read the answer
        # table are appended, and a step runs in the PeTTa child after the load. Under the default (legacy) none
        # of this is touched: kb_text and the call below are exactly what they always were.
        run_kwargs: dict = {}
        if pln_chainer.chainer_mode() == "pln":
            prepared = pln_chainer.prepare(list(zip(kb_names, kb_blocks)), expressions=expressions)
            kb_text = prepared.kb_text
            if prepared.step is not None:
                run_kwargs["after_load"] = prepared.step
        # ---- end of PLN_CHAINER=pln ----
        remaining = _remaining_deadline()
        if remaining is not None and remaining <= 0:
            raise MettaRuntimeError(
                "the request's time budget was used up before this part of the program could run",
                kind="timeout")
        if "after_load" in run_kwargs and remaining is not None:
            run_kwargs["after_load"].deadline_s = remaining         # the step plans against the time this part has left
        start = time.monotonic()
        raw: list[list[str]] = runtime.run_program(kb_text, expressions, deadline_s=remaining, **run_kwargs)
        elapsed = int((time.monotonic() - start) * 1000)

        results: list[PLNAtomResult] = []
        for index, result_group in enumerate(raw):
            for atom_str in result_group:
                results.append(PLNAtomResult(atom=atom_str, stv=_stv_from_atom(atom_str),
                                             expr_index=index))

        results = _apply_threshold(results, confidence_threshold)
        return PLNRunResult(
            status="ok" if results else "empty",
            results=results,
            query_time_ms=elapsed,
            mode="runtime",
            runtime_name=runtime_name,
            trace=getattr(run_kwargs.get("after_load"), "trace", None),
        )
    except Exception as exc:   # noqa: BLE001
        return PLNRunResult(
            status="error", error=str(exc),
            error_code=_RUNTIME_ERROR_CODES.get(getattr(exc, "kind", ""), "runtime_error"),
            runtime_name=runtime_name,
        )


# ── Public API ─────────────────────────────────────────────────────────────────

def run_query(
    metta_query: str,
    confidence_threshold: float = 0.0,
    kb_files: Optional[list[Path]] = None,
    extra_atoms: Optional[str] = None,
) -> PLNRunResult:
    """Execute a MeTTa query on PeTTa.

    Parameters
    ----------
    metta_query:
        MeTTa expression(s) to execute.
    confidence_threshold:
        Minimum STV confidence for results to be included.
    kb_files:
        Additional .metta files to load alongside the application KB.
    extra_atoms:
        Optional MeTTa text added after the KB files.
    """
    return _runtime_run(metta_query, confidence_threshold, kb_files, extra_atoms)


def _pln_selected() -> bool:
    """Is `PLN_CHAINER=pln` in force (and valid)? A configuration the chainer would refuse counts as legacy here; the
    refusal itself comes from the run."""
    try:
        return pln_chainer.chainer_mode() == "pln"
    except pln_chainer.PlnChainerError:
        return False


def net_per_compound(scored: list["ScoredCompound"]) -> list["ScoredCompound"]:
    """One entry per compound, by THE NET (ontology.drugage_fold.net_of_signed), from the derivations the engine gave.

    Under the paper-level fold a compound has up to two derivations to Mortality, a protective (Neg) and a harmful (Pos)
    one. The legacy ranking keeps the best of a compound's derivations, which here would drop the harmful item and rank
    Resveratrol by its protective side only; the net subtracts them instead, with the same arithmetic the Python twin
    (`top_compounds`) uses. A compound with one derivation keeps its atom untouched. Two derivations of one SIGN cannot come
    from the fold (it pools them); should they (a research setting), the stronger one stands for the direction."""
    from ontology.drugage_fold import net_of_signed
    by: dict[str, dict[str, ScoredCompound]] = {}
    for sc in scored:
        per = by.setdefault(sc.compound, {})
        cur = per.get(sc.sign)
        if cur is None or sc.strength * sc.confidence > cur.strength * cur.confidence:
            per[sc.sign] = sc
    out: list[ScoredCompound] = []
    for compound, per in by.items():
        if len(per) == 1:
            out.append(next(iter(per.values())))
            continue
        score, sign, strength, confidence = net_of_signed([(sg, sc.strength, sc.confidence) for sg, sc in per.items()])
        atom = f"(scored {compound} {score!r} (signed {sign} (stv {strength!r} {confidence!r})))"
        out.append(ScoredCompound(compound, score, sign, strength, confidence, atom))
    return out


def run_drugage_ranking(
    compounds: list[str],
    *,
    outcome: str = "Mortality",
    best_per_compound: bool = True,
    limit: Optional[int] = None,
    source: Optional[Path] = None,
    confidence_threshold: float = 0.0,
    strategy: str = "linear",
) -> tuple[PLNRunResult, list]:
    """Rank real DrugAge compounds by calibrated, signed effect on lifespan.

    Selects DrugAge rows matching `compounds` and passes them to the application
    KB. Scores each compound against `outcome` (default Mortality, preserving
    the Neg=beneficial convention of the Lifespan-to-Mortality link).

    Two strategies, same arithmetic:

    ``linear`` (default)
        One `(score-candidate &self <C> <outcome>)` expression per compound, all
        in ONE space, then sorted in Python. Cost is linear in the pool size and
        each compound comes back as its OWN atom with its OWN truth value — so
        `confidence_threshold` can finally filter per compound.
    ``metta_sort``
        The original single `(rank-interventions &self (…) <outcome>)` call,
        which sorts inside MeTTa. Kept because it is the reference
        implementation the ordering is defined by; `tests/test_drugage_ranking_
        strategies.py` asserts the two agree. Its MeTTa insertion sort is O(n^2)
        with a very large constant (measured: n=5 1.1 s, n=8 3.0 s, n=10 6.1 s
        against the full build), which is what froze the API for 115 s on a
        35-compound request.

    Returns (PLNRunResult, selected_rows). The result's FIRST atom is the ranked
    tuple (the long-standing contract the formatter and tests parse), followed by
    one atom per scored compound. selected_rows carries the provenance of exactly
    which rows were injected.

    Under ``PLN_CHAINER=pln`` (core/pln_chainer.py) the ranking is by THE NET of ontology/drugage_fold.py: the slice holds
    every row of the requested compounds by default, because the fold pools rows by paper. The engine derives a protective and a harmful item per
    compound, and each compound is listed once, by the net of its two. ``strategy="metta_sort"`` then ranks the same way
    (the MeTTa insertion sort cannot combine two derivations of one compound).
    """
    from ontology.drugage_selector import build_drugage_slice, ranking_selection_metta

    pln = _pln_selected()
    slice_text, rows = build_drugage_slice(
        compounds,
        best_per_compound=False if pln else best_per_compound,
        limit=limit,
        source=source,
    )
    # Candidate atoms = the compounds actually present in the slice (a requested
    # compound with no matching row simply drops out — no false ranking).
    cands = sorted({r.compound for r in rows})
    if not cands:
        return PLNRunResult(status="empty", mode="runtime"), rows

    # Keep the entire KB available for chaining, with the DrugAge portion of
    # the ranking limited to the evidence rows reported to the caller.
    selected_atoms = "\n".join([slice_text, ranking_selection_metta(rows)])

    if strategy == "metta_sort" and not pln:
        query = f"!(rank-interventions &self ({' '.join(cands)}) {outcome})"
        result = run_query(
            query,
            confidence_threshold=confidence_threshold,
            extra_atoms=selected_atoms,
        )
        return result, rows

    if strategy not in ("linear", "metta_sort"):
        raise ValueError(f"unknown ranking strategy: {strategy!r}")

    # One expression per compound gives each compound its own result group.
    query = "\n".join(f"!(score-candidate &self {c} {outcome})" for c in cands)
    raw = run_query(
        query,
        confidence_threshold=0.0,          # filtered per compound below
        extra_atoms=selected_atoms,
    )
    if raw.status == "error":
        return raw, rows

    scored: list[ScoredCompound] = []
    for atom in raw.results:
        scored.extend(parse_scored(atom.atom))
    # `infer` yields one derivation per matching row; best_per_compound keeps
    # that at one, but de-duplicate defensively so a widened slice cannot
    # produce two entries for the same compound.
    if pln:
        by_compound = {sc.compound: sc for sc in net_per_compound(scored)}
    else:
        by_compound = {}
        for sc in scored:
            best = by_compound.get(sc.compound)
            if best is None or sc.score > best.score:
                by_compound[sc.compound] = sc
    kept = [
        sc for sc in by_compound.values()
        if confidence_threshold <= 0 or sc.confidence >= confidence_threshold
    ]
    # Descending by score = most protective first, identical to sort-scored.
    kept.sort(key=lambda sc: (-sc.score, sc.compound))

    if not kept:
        return PLNRunResult(
            status="empty",
            mode=raw.mode,
            query_time_ms=raw.query_time_ms,
            trace=raw.trace,
        ), rows

    ranked_tuple = "(" + " ".join(sc.atom for sc in kept) + ")"
    results = [PLNAtomResult(ranked_tuple, _stv_from_atom(ranked_tuple))]
    results.extend(PLNAtomResult(sc.atom, {"strength": sc.strength, "confidence": sc.confidence})
                   for sc in kept)
    return PLNRunResult(
        status="ok",
        results=results,
        query_time_ms=raw.query_time_ms,
        mode=raw.mode,
        trace=raw.trace,
    ), rows


@dataclass
class CellAgeEffect:
    """One `(Effect <gene> CellularSenescence <sign> (stv s c))` the engine lifted."""
    gene_atom: str
    sign: str            # "Pos" = induces senescence | "Neg" = inhibits it
    strength: float
    confidence: float
    atom: str
    #: The CellAge row this link was lifted from, and the qualifiers that row
    #: carries. The LINK itself is identical for every curated row of a gene (the
    #: strength is a single curated prior), so without this a gene with three
    #: rows comes back as three indistinguishable objects and the caller cannot
    #: tell whether that is three findings or one repeated. None when the
    #: engine's results could not be aligned to the injected rows one-to-one.
    row_id: Optional[str] = None
    senescence_type: Optional[str] = None
    cell_context: Optional[str] = None
    pmid: Optional[str] = None

    @property
    def direction(self) -> str:
        return "induces_senescence" if self.sign == "Pos" else "inhibits_senescence"

    def as_dict(self) -> dict:
        return {
            "gene_atom": self.gene_atom,
            "sign": self.sign,
            "direction": self.direction,
            "strength": self.strength,
            "confidence": self.confidence,
            "atom": self.atom,
            "row_id": self.row_id,
            "senescence_type": self.senescence_type,
            "cell_context": self.cell_context,
            "pmid": self.pmid,
            # Named so a caller can never mistake this for the ETL's own
            # `(Causes … (stv 0.82 0.70))` numbers, which are not calibrated.
            "confidence_source": "epistemic_calibration.metta: "
                                 "(evidence-confidence InVitro)",
            "strength_source": "cellage_calibration.metta §1: curated prior "
                               "(CellAge records a direction, not a magnitude)",
        }


_CELLAGE_EFFECT_RE = re.compile(
    r"\(Effect\s+(?P<gene>\S+)\s+CellularSenescence\s+(?P<sign>Pos|Neg)\s+"
    r"\(stv\s+(?P<strength>[-+\d.eE]+)\s+(?P<confidence>[-+\d.eE]+)\)\)"
)


def parse_cellage_effects(atom: str) -> list[CellAgeEffect]:
    """Every `(Effect … CellularSenescence …)` link inside `atom`."""
    out: list[CellAgeEffect] = []
    for m in _CELLAGE_EFFECT_RE.finditer(atom):
        try:
            out.append(CellAgeEffect(
                gene_atom=m.group("gene"),
                sign=m.group("sign"),
                strength=float(m.group("strength")),
                confidence=float(m.group("confidence")),
                atom=m.group(0),
            ))
        except ValueError:   # a malformed number never breaks a lookup
            continue
    return out


def run_cellage_effects(
    genes: list[str],
    *,
    limit: Optional[int] = None,
    source: Optional[Path] = None,
    confidence_threshold: float = 0.0,
) -> tuple[PLNRunResult, list, list[CellAgeEffect]]:
    """Lift the CellAge rows for `genes` into calibrated senescence Effect links.

    Selects CellAge rows for `genes` and evaluates `(cellage-effect &self <row>)`
    once per row in the application KB. One expression per row preserves the
    truth value and provenance of each link.

    Per-row rather than per-gene on purpose: a gene with three curated rows (TP53
    has three, one per senescence type) yields three links, and merging them into
    one verdict would report a number no row states.

    Returns (PLNRunResult, selected_rows, parsed_effects). An empty selection is
    reported as `status="empty"` — an absence of CURATED ROWS, never an assertion
    that the gene does not affect senescence.
    """
    from ontology.cellage_selector import build_cellage_slice

    slice_text, rows = build_cellage_slice(
        genes,
        limit=limit,
        source=source,
    )
    if not rows:
        return (
            PLNRunResult(
                status="empty",
                mode="runtime",
            ),
            rows,
            [],
        )

    query = "\n".join(f"!(cellage-effect &self {r.row_id})" for r in rows)
    raw = run_query(
        query,
        confidence_threshold=confidence_threshold,
        extra_atoms=slice_text,
    )
    effects: list[CellAgeEffect] = []
    for atom in raw.results:
        for effect in parse_cellage_effects(atom.atom):
            # Expression indices retain provenance when a row has no answer or
            # confidence filtering drops its answer.
            if atom.expr_index is not None and 0 <= atom.expr_index < len(rows):
                row = rows[atom.expr_index]
                effect.row_id = row.row_id
                effect.senescence_type = row.senescence_type
                effect.cell_context = row.cell_context
                effect.pmid = row.pmid
            effects.append(effect)
    return raw, rows, effects

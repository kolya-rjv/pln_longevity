"""Syntax, symbol and grounding validation for generated MeTTa queries.

Three checks, no MeTTa evaluation (which would need the Hyperon runtime):

1. balanced parentheses;
2. every symbol is known — measured against the ACTUAL ground atoms when a
   `RuntimeInventory` is supplied, not just the type declarations the registry
   harvests;
3. every predicate the query calls holds facts. A query over a declared-but-
   empty predicate is well-formed and returns nothing, which is the single most
   confusing failure mode the 2026-09-18 API evaluation reported.

Two more checks apply only when the selected runtime is PeTTa (PLN_RUNTIME=petta);
under hyperon the validator behaves exactly as it always did:

4. the program uses none of the forms PeTTa must not be given
   (`core.metta_runtime.PETTA_REFUSED_FORMS`, the literal-spelling text scan
   derived from `PETTA_ALLOWED_FUN_NAMES`'s allowlist): `add-atom`,
   `remove-atom` and a `(= ...)` definition change PeTTa's process-global
   space, `assert` and `test` halt the process, `import!`, `py-call`,
   `shell` ... reach the host;
5. a query HEAD that names one of those same unallowed PeTTa builtins is
   rejected even when `registry`/`inventory` call the symbol "known" —
   `with_injected`/`merged_inventory` harvest a caller's own `extra_atoms`
   into the same structures a trusted `.metta` file populates, with no
   record of which one declared a given name once merged, so a bare type
   declaration for, say, `add-translator-rule!` must not read as "this is a
   real, callable predicate the query may use" just because it is
   grounded/declared SOMEWHERE in the merged `inventory`.

One more check applies only under PLN_CHAINER=pln (core/pln_chainer.py); under the default chainer the
validator behaves exactly as it always did:

6. the text does not write `PLNAnswer`, the table the pln chainer derives its `infer`/`explain` answers into.
   A caller's `extra_atoms` or query that wrote it would forge an answer.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from core.metta_runtime import (
    PETTA_ALLOWED_FUN_NAMES, PETTA_KNOWN_FUN_NAMES, petta_refused_forms, selected_runtime_name,
)
from core.pln_chainer import answer_head_refusal, audit_symbols
from ontology.expansion_schema import find_host_access
from ontology.inventory import RuntimeInventory
from ontology.registry import OntologyRegistry

# ── Always-valid built-in MeTTa / PLN symbols ─────────────────────────────────
_BUILTINS: set[str] = {
    # Control flow
    "match", "let", "let*", "if", "empty", "case",
    # Non-determinism and tuple surgery. These are hyperon stdlib names the
    # CURATED LAYERS THEMSELVES use — `resolve-lever` is built out of
    # `collapse`/`car-atom`/`superpose`, `cf-vias` out of `cons-atom` — so a
    # caller writing an idiomatic query against this KB got a 422 naming a
    # symbol the engine ships. Same false negative as the 71 ground-fact
    # arguments the registry did not harvest, in a different place. Each name
    # below was checked against `!(get-type …)` on hyperon 0.2.10 and has a
    # real arrow type; `flip` was checked too and does NOT, so it is absent.
    "superpose", "collapse", "car-atom", "cdr-atom", "cons-atom", "decons-atom",
    "size-atom", "index-atom", "min-atom", "max-atom", "quote", "unify",
    # Spaces and types — a caller inspecting the KB rather than querying it.
    "get-type", "get-atoms", "new-space", "add-atom", "remove-atom",
    # Logic
    "not", "and", "or",
    # PLN links
    "stv", "Inheritance", "Similarity", "Evaluation", "Member",
    "ImplicationLink", "AndLink", "OrLink", "NotLink",
    # Arithmetic / comparison
    ">", "<", ">=", "<=", "=", "!=", "+", "-", "*", "/",
    "pair", "fst", "snd", "==",
    "pow-math", "sqrt-math", "abs-math", "sin-math", "log-math", "xor",
    # Atoms / types
    "&self",
    # "&self" is written as the token `&self` in MeTTa but the symbol regex
    # [A-Za-z][A-Za-z0-9_-]* strips the leading `&` and captures only `self`.
    # Add both spellings so the validator never flags &self as unknown.
    "self",
    "Number", "Bool", "String", "Atom",
    "True", "False",
}

_SYMBOL_RE  = re.compile(r"[A-Za-z][A-Za-z0-9_\->]*")
_VARIABLE_RE = re.compile(r"\$[A-Za-z][A-Za-z0-9_\-]*")

# Numbers, including scientific notation. The symbol regex above happily matches
# the `e-75` inside `2.0e-75`, so a query carrying a real p-value used to be
# rejected for two "unknown symbols" that are not symbols at all. Blank numeric
# literals out before tokenising.
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")

# String literals are DATA, not symbols. The KB is full of them — every
# publication title, every reported-outcome phrase — so tokenising inside them
# turned an ordinary query like
#   (match &self (PublicationTitle $p "DNA methylation GrimAge predicts lifespan") $p)
# into four "unknown symbols" and a 422 on /metta/run.
_STRING_RE = re.compile(r'"[^"]*"')

# The head of each top-level application in the query — i.e. the predicates and
# functions the query actually calls.
_HEAD_RE = re.compile(r"\(\s*([A-Za-z][A-Za-z0-9_\-]*)")
# The same, for the PeTTa check below, with a trailing `!`: PeTTa's own naming convention for a
# mutating/effectful builtin (`add-translator-rule!`, `change-state!`, `bind!`, `import!`, `println!`, ...),
# and exactly the shape of name that check exists to catch — `_HEAD_RE` would turn
# `(add-translator-rule! ...)`'s head into `add-translator-rule`, which matches nothing in
# PETTA_KNOWN_FUN_NAMES and would never be flagged. Kept apart from `_HEAD_RE` so that the hyperon path
# reads exactly the heads it always read, whatever a name ends in.
_PETTA_HEAD_RE = re.compile(r"\(\s*([A-Za-z][A-Za-z0-9_\-]*!?)")


@dataclass
class ValidationResult:
    valid: bool
    issues: List[str] = field(default_factory=list)
    #: Non-fatal observations. A query can be perfectly well-formed and still be
    #: guaranteed to return nothing — that is the "valid but empty" failure the
    #: 2026-09-18 evaluation hit 6 times in 36 questions.
    warnings: List[str] = field(default_factory=list)
    #: Predicates the query uses that are DECLARED in the ontology but hold no
    #: ground facts in the runtime KB.
    ungrounded_predicates: List[str] = field(default_factory=list)


def merge_validation_results(
    *parts: ValidationResult, labels: Optional[Sequence[str]] = None
) -> ValidationResult:
    """One verdict for a program validated in pieces (one piece per space).

    With `labels`, each piece's issues and warnings say which space raised them —
    the same symbol can be fine in one space and unknown in the other.
    """
    def tag(i: int, text: str) -> str:
        return f"[{labels[i]}] {text}" if labels else text

    def unique(items):
        return list(dict.fromkeys(items))

    return ValidationResult(
        valid=all(p.valid for p in parts),
        issues=unique(tag(i, x) for i, p in enumerate(parts) for x in p.issues),
        warnings=unique(tag(i, x) for i, p in enumerate(parts) for x in p.warnings),
        ungrounded_predicates=unique(u for p in parts for u in p.ungrounded_predicates),
    )


def strip_metta_comments(text: str) -> str:
    """Blank out `;` comments (a quoted `;` is data) so no tokenizer reads them.

    MeTTa treats everything after an unquoted `;` as a comment: it is not evaluated, so it is
    not a symbol and not a parenthesis. A patient file starts with `;;` header lines (the My
    Patient tab's download does), and `/metta/run` validated every word of them as a symbol:
    the tab's own file failed the validator it is meant to be loaded through."""
    out: list[str] = []
    in_string = False
    in_comment = False
    for ch in text:
        if in_comment:
            out.append("\n" if ch == "\n" else " ")
            if ch == "\n":
                in_comment = False
            continue
        if ch == '"':
            in_string = not in_string
        elif ch == ";" and not in_string:
            in_comment = True
            out.append(" ")
            continue
        out.append(ch)
    return "".join(out)


def _balanced_parens(expr: str) -> bool:
    depth = 0
    for ch in expr:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def validate(
    metta_query: str,
    registry: OntologyRegistry,
    inventory: Optional[RuntimeInventory] = None,
    runtime: Optional[str] = None,
) -> ValidationResult:
    """Check a MeTTa query for syntax, symbol and GROUNDING issues.

    `registry` is the historical symbol source: it harvests type declarations,
    rule heads, `Inheritance` and `InstanceOf`, and nothing else. That leaves it
    wrong in both directions, which is why `inventory` exists:

    * it does not know the arguments of ordinary ground facts, so real symbols
      (`MTORC1`, `AMPK`, `Mouse`, `Human`) were reported as unknown and
      `/metta/run` answered 422 to queries the runtime would have served;
    * it cannot tell a declared predicate from a populated one, so a query over
      `TargetsHallmark` — declared in logical_predicates.metta, zero facts at
      the time — validated cleanly and returned nothing. (That predicate has
      since been populated by `hallmark_targeting.metta`; `Predicts` is the
      current example of the same shape. The bug was never about which
      predicate it was.)

    When an inventory is supplied, an unknown symbol means unknown to the ACTUAL
    atoms, and using a declared-but-empty predicate becomes an explicit warning
    instead of a silent empty result.

    `runtime` names the runtime the program will run on ("hyperon" | "petta" |
    "auto"); None means the one PLN_RUNTIME selects. Only "petta" adds a check.
    """
    metta_query = strip_metta_comments(metta_query)
    if not metta_query.strip():
        return ValidationResult(valid=True)

    issues: list[str] = []
    warnings: list[str] = []
    ungrounded: list[str] = []

    if not _balanced_parens(metta_query):
        issues.append("Unbalanced parentheses in MeTTa query.")

    forged = answer_head_refusal(metta_query)
    if forged:
        issues.append(forged)

    petta_selected = selected_runtime_name(runtime) == "petta"
    if petta_selected:
        refused = petta_refused_forms(metta_query)
        if refused:
            issues.append(
                f"Form(s) not allowed under the PeTTa runtime: {', '.join(refused)}"
            )

    # Never run on a caller's behalf, whatever the inventory knows: the unknown-
    # symbol check below is not a security control (a caller's own injected
    # atoms can make any symbol "known").
    host_access = find_host_access(metta_query)
    if host_access:
        issues.append(
            "Operation(s) that reach the host are not allowed in a query: "
            + ", ".join(host_access)
        )

    # Blank out string and numeric literals first: the words inside a quoted
    # string are data, and `2.0e-75` must not contribute `e-75`.
    scrubbed = _NUMBER_RE.sub(" ", _STRING_RE.sub(' "" ', metta_query))

    if inventory is not None or not registry.is_empty():
        variable_names = {v.lstrip("$") for v in _VARIABLE_RE.findall(metta_query)}
        unknown: list[str] = []
        pln_audit = audit_symbols() if "PLN" in metta_query else frozenset()    # PLN_CHAINER=pln: the step's audit atoms
        for tok in sorted(set(_SYMBOL_RE.findall(scrubbed))):
            if tok in _BUILTINS or tok in variable_names or tok in pln_audit:
                continue
            if inventory is not None and inventory.knows_symbol(tok):
                continue
            if registry.get(tok) is not None:
                continue
            try:
                float(tok)
                continue
            except ValueError:
                pass
            unknown.append(tok)
        if unknown:
            issues.append(
                f"Symbol(s) not found in loaded ontology: {', '.join(sorted(unknown))}"
            )

    #: A head PeTTa itself registers but this adapter does not allow to run — see
    #: `core.metta_runtime.PETTA_ALLOWED_FUN_NAMES`'s docstring for the full reasoning.
    _petta_unallowed_builtins = PETTA_KNOWN_FUN_NAMES - PETTA_ALLOWED_FUN_NAMES
    if inventory is not None:
        petta_builtin_heads: list[str] = []
        for head in sorted(set((_PETTA_HEAD_RE if petta_selected else _HEAD_RE).findall(metta_query))):
            if head in _BUILTINS:
                continue
            # A symbol is "known" here because SOME .metta text declared it — the trusted KB files, or
            # the caller's own `extra_atoms` (`core.patient_context.with_injected`/`merged_inventory`
            # harvest both into the SAME `registry`/`inventory` this function is handed, with no
            # provenance kept once merged). `inventory.declared_only`/`functions` cannot tell "a real KB
            # rule" apart from "a bare `(: name (-> …))` the caller just wrote" — both populate the same
            # dict entry. Under PeTTa that distinction matters for one specific case: a name that is ALSO
            # one of PeTTa's own builtins outside `PETTA_ALLOWED_FUN_NAMES` is not an ordinary
            # declared-but-empty predicate a caller could have legitimately introduced — it is a form the
            # engine itself refuses to run, and MUST NOT validate merely as "well-formed, returns nothing"
            # (it does not return nothing: `_install_petta_sandbox` refuses it). A caller declaring such a
            # symbol via `extra_atoms` — exactly how the verifier's own reproduction made an otherwise
            # "unknown symbol" head read as known to this function — must not make it validate as callable.
            if petta_selected and head in _petta_unallowed_builtins:
                petta_builtin_heads.append(head)
                continue
            # `declared_only` is checked FIRST: a declared predicate is also in
            # `functions` (it carries a `(-> …)` signature), and skipping on
            # that would hide exactly the case this check exists for.
            if head in inventory.declared_only:
                ungrounded.append(head)
        if petta_builtin_heads:
            # Independent of (and a stronger statement than) the `petta_refused_forms` scan above: that
            # scan already catches every one of these as a literal token anywhere in `metta_query`; this
            # catches the same names specifically in HEAD position, so the result does not depend on
            # `inventory`/`registry` ever treating one of them as a legitimate, callable, declared-only
            # predicate just because something — trusted KB or caller `extra_atoms` alike — declared it.
            issues.append(
                "Head(s) name a PeTTa builtin outside the allowed set, not a predicate this knowledge "
                "base defines — declaring a type for one of these does not make it callable: "
                + ", ".join(sorted(petta_builtin_heads))
            )
        if ungrounded:
            warnings.append(
                "Declared but EMPTY in the runtime knowledge base — this query "
                "is well-formed and will return nothing: "
                + ", ".join(ungrounded)
                + ". See GET /kb/schema for the predicates that hold facts."
            )

    return ValidationResult(
        valid=len(issues) == 0,
        issues=issues,
        warnings=warnings,
        ungrounded_predicates=ungrounded,
    )

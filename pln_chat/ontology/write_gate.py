"""One gate every ontology write passes, whichever surface asked for it.

Why this exists
---------------
`POST /ontology/expand` gates what it extracts: `expansion_schema.check_entry`
refuses an entry that mints a predicate, hand-types a truth value, redefines a
calibration constant or cites no paper. `POST /ontology/apply` gated *the path*
— `_ensure_allowed_target` confines the write to the two ontology roots — and
then appended `metta_block` **verbatim**. Nothing required that block to be the
one `/ontology/expand` produced, and nothing stopped it naming a curated file.

Measured on this checkout: a single unauthenticated request appending

    (= (evidence-confidence RCT_Human) 0.05)

to `epistemic_calibration.metta` re-tiers every human trial in the knowledge
base, permanently, for every subsequent caller on that deployment — and the
change is invisible in the response, which just says `applied: true`. The same
door takes an append large enough to push a curated file past
`PLN_MAX_KB_FILE_BYTES`, at which point the runtime silently stops loading it
and answers get quietly thinner rather than erroring.

So the gate here is three questions, asked of every write:

1. **Is this file yours to write?** Curated `.metta` files are the repository's
   reviewed content. Appends go to `CUSTOM_ONTOLOGY_DIR`; writing a curated
   file needs `PLN_ALLOW_CURATED_WRITES=1`, which an operator sets knowing what
   it means.
2. **Does the block clear the same schema gate the extractor clears?** The
   identical `check_entry` call, so the two doors cannot disagree about what
   the knowledge base will accept.
3. **Does the file stay loadable?** A file that grows past the KB size cap stops
   being read, and a write that silently un-loads a layer is worse than a
   refusal.

The Gradio "Apply to Ontology" button is mounted on the same ASGI app and is
reachable by anyone who can reach the API, so it calls this too.

Two more questions since the 2026-11 security review
----------------------------------------------------
4. **Is the block data?** `expansion_schema.find_executable_code` refuses any
   `!`, space reference, `py-` bridge or other side-effecting operation, on
   EVERY write, schema-checked or not. Without it a block
   `!((py-atom os.makedirs) "<dir>")` was appended and then executed by the
   next unrelated query.
5. **Is the NAME safe?** The review wrote that block to
   `cellage_metadata.metta`: a name in the runtime stack with no file in the
   repo root, so the custom file took its place in every later query. And
   `/ontology/expand` with `new_filename: "epistemic_calibration"` (no suffix)
   created a custom twin of the calibration layer, because names were compared
   before they were normalised. The Gradio expander only did
   `strip().rstrip(".metta")` (which strips CHARACTERS) and wrote
   `../../../../GRADIO_ESCAPE.metta` outside the tree. So there is now ONE
   normaliser (`normalise_ontology_filename`), ONE resolver
   (`resolve_ontology_target`) and ONE path check (`check_target_path`), and
   both surfaces use them. No written file may take a name that a stack names
   or that already exists elsewhere, compared case-insensitively.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Optional

from config import (
    CUSTOM_ONTOLOGY_DIR,
    ONTOLOGY_DIR,
    PLN_ALLOW_CURATED_WRITES,
    PLN_MAX_APPLY_BYTES,
    PLN_MAX_KB_FILE_BYTES,
)
from ontology.expansion_schema import GateFinding, check_entry, find_executable_code
from ontology.inventory import RuntimeInventory


@dataclass
class OntologyWriteRefused(Exception):
    """A write this service will not perform, with the reason a caller needs."""
    code: str
    message: str
    findings: list[GateFinding] = field(default_factory=list)
    status_code: int = 422

    def __str__(self) -> str:
        return self.message

    def as_detail(self) -> dict:
        detail: dict = {"code": self.code, "message": self.message}
        if self.findings:
            detail["refusals"] = [f.as_dict() for f in self.findings]
        return detail


_STEM_RE = re.compile(r"[A-Za-z0-9_]+")
_SUFFIX = ".metta"


def _invalid_name(field_name: str, why: str) -> OntologyWriteRefused:
    return OntologyWriteRefused(
        code="invalid_ontology_filename",
        message=(
            f"{field_name} must be a plain file name of letters, digits and "
            f"underscores, optionally ending in .metta ({why})."
        ),
        status_code=422,
    )


def normalise_ontology_filename(value: object, *, field_name: str = "target_file") -> str:
    """The one normaliser every ontology write uses. Returns `<stem>.metta`.

    Strips surrounding whitespace, removes ONE `.metta` suffix (any case), and
    refuses path separators, `..`, absolute paths and any stem character
    outside `[A-Za-z0-9_]`. The result is always a bare basename.
    """
    if not isinstance(value, str):
        raise _invalid_name(field_name, "not a string")
    name = value.strip()
    if not name:
        raise _invalid_name(field_name, "empty")
    if "/" in name or "\\" in name or ".." in name or "\x00" in name or Path(name).is_absolute():
        raise _invalid_name(field_name, "path separators, '..' and absolute paths are refused")
    stem = name[: -len(_SUFFIX)] if name.lower().endswith(_SUFFIX) else name
    if not _STEM_RE.fullmatch(stem):
        raise _invalid_name(field_name, f"'{stem}' has a character outside [A-Za-z0-9_]")
    return f"{stem}{_SUFFIX}"


def stack_file_names(extra: Iterable[str] = ()) -> frozenset[str]:
    """Lower-cased names of every file any runtime stack loads.

    Read from every stack constant in core/pln_runner.py (paths and name
    tuples alike) plus `extra`: the API's and the UI's `_INFERENCE_STACK`,
    which live in those modules and are passed in by them.
    """
    from core import pln_runner

    names: set[str] = {n.lower() for n in extra}
    for attr in dir(pln_runner):
        if not attr.isupper() or not ("STACK" in attr or "FILES" in attr or "BASELINE" in attr):
            continue
        value = getattr(pln_runner, attr)
        items = value if isinstance(value, (list, tuple, frozenset, set)) else [value]
        for item in items:
            if isinstance(item, Path):
                names.add(item.name.lower())
            elif isinstance(item, str) and item.lower().endswith(_SUFFIX):
                names.add(item.lower())
    return frozenset(names)


def _names_in(directory: Path) -> dict[str, Path]:
    """{lower-cased name: path} for the .metta files directly in `directory`."""
    if not directory.exists():
        return {}
    return {p.name.lower(): p for p in sorted(directory.glob("*.metta"))}


def check_target_path(
    path: Path,
    *,
    stack_names: Iterable[str] = (),
    ontology_dir: Optional[Path] = None,
    custom_dir: Optional[Path] = None,
) -> None:
    """The one allowed-target check. Raise unless `path` may be written.

    A target is either a file directly in the repo root (a curated file, which
    `guard_ontology_write` then refuses unless curated writes are enabled) or a
    file directly in the custom directory whose name no stack uses and no root
    file has, compared case-insensitively. A custom file never takes a stack
    file's place.
    """
    root = (ontology_dir or ONTOLOGY_DIR).resolve(strict=False)
    custom = (custom_dir or CUSTOM_ONTOLOGY_DIR).resolve(strict=False)
    resolved = Path(path).resolve(strict=False)
    if resolved.parent not in (root, custom) or ".." in Path(path).parts:
        raise OntologyWriteRefused(
            code="invalid_ontology_filename",
            message="Ontology target resolves outside an allowed ontology directory.",
            status_code=422,
        )
    normalise_ontology_filename(resolved.name)
    if resolved.parent == custom and resolved.parent != root:
        lowered = resolved.name.lower()
        if lowered in stack_file_names(stack_names) or lowered in _names_in(root):
            raise OntologyWriteRefused(
                code="reserved_ontology_filename",
                message=(
                    f"'{resolved.name}' is the name of a file the runtime stack loads "
                    f"or of a curated file. A custom file may never take its place; "
                    f"choose another name."
                ),
                status_code=403,
            )


def resolve_ontology_target(
    value: Optional[str],
    *,
    discovered: Mapping[str, Path],
    stack_names: Iterable[str] = (),
    ontology_dir: Optional[Path] = None,
    custom_dir: Optional[Path] = None,
    must_be_new: bool = False,
    field_name: str = "target_file",
) -> Path:
    """The one resolver: a caller's file name to the path a write may use.

    An existing file (`discovered`, or anything in the two directories) is
    matched case-insensitively and returned as itself; a curated one is still
    refused by `guard_ontology_write` unless curated writes are enabled. A new
    name lands in the custom directory and may not be a stack file's name.
    `must_be_new` (the "create new file" choices) refuses any existing name.
    """
    root = ontology_dir or ONTOLOGY_DIR
    custom = custom_dir or CUSTOM_ONTOLOGY_DIR
    name = normalise_ontology_filename(value, field_name=field_name)
    lowered = name.lower()

    existing: dict[str, Path] = {}
    existing.update(_names_in(custom))
    existing.update({k.lower(): Path(p) for k, p in discovered.items()})
    existing.update(_names_in(root))            # a root file always wins a collision
    found = existing.get(lowered)

    if must_be_new and found is not None:
        raise OntologyWriteRefused(
            code="ontology_file_exists",
            message=(
                f"'{name}' already exists as '{found.name}'. Choose it as the target "
                f"file to append to it, or pick a new name."
            ),
            status_code=409,
        )
    if found is None and lowered in stack_file_names(stack_names):
        raise OntologyWriteRefused(
            code="reserved_ontology_filename",
            message=(
                f"'{name}' is the name of a file the runtime stack loads. A custom "
                f"file may never take its place; choose another name."
            ),
            status_code=403,
        )
    target = found if found is not None else Path(custom) / name
    check_target_path(target, stack_names=stack_names, ontology_dir=root, custom_dir=custom)
    return target


#: The header an operator sends to write to the ontology (see config.PLN_OPERATOR_KEYS).
OPERATOR_KEY_HEADER_NAME = "X-Operator-Key"


def operator_write_refusal(
    presented: Optional[str],
    *,
    api_keys: Iterable[str],
    operator_keys: Iterable[str],
    api_keys_configured: bool = False,
    operator_keys_configured: bool = False,
) -> Optional[OntologyWriteRefused]:
    """None when this caller may write to the ontology, else the refusal to raise.

    Open when the deployment configures no keys at all (the default, unchanged);
    otherwise a write needs a key from `operator_keys`, and with API keys on but
    no operator key configured, writes are switched off.

    The two `*_configured` flags say a key FILE is configured (PLN_API_KEYS_FILE /
    PLN_OPERATOR_KEYS_FILE). A configured file counts as "keys set" even while it
    is empty, missing or malformed, so emptying or breaking it never opens writes.
    """
    import secrets

    api_keys, operator_keys = list(api_keys), list(operator_keys)
    api_on = bool(api_keys) or api_keys_configured
    operator_on = bool(operator_keys) or operator_keys_configured
    if not api_on and not operator_on:
        return None
    if not operator_on:
        return OntologyWriteRefused(
            code="ontology_writes_disabled",
            message=(
                "This deployment requires API keys but configures no operator key "
                "(PLN_OPERATOR_KEYS), so ontology writes are switched off."
            ),
            status_code=403,
        )
    offered = (presented or "").encode("utf-8", "surrogateescape")
    if presented and any(secrets.compare_digest(offered, k.encode("utf-8")) for k in operator_keys):
        return None
    return OntologyWriteRefused(
        code="operator_key_required",
        message=(
            f"Writing to the ontology needs an operator key in the "
            f"{OPERATOR_KEY_HEADER_NAME} header."
        ),
        status_code=403,
    )


def is_curated(path: Path) -> bool:
    """True when `path` is one of the repository's reviewed ontology files.

    Curated means "lives directly in ONTOLOGY_DIR" — the repo root, which is
    where the runtime KB set is read from. A file under CUSTOM_ONTOLOGY_DIR is
    caller-generated by construction and is the intended landing place.
    """
    resolved = path.resolve(strict=False)
    custom = CUSTOM_ONTOLOGY_DIR.resolve(strict=False)
    if resolved.parent == custom:
        return False
    return resolved.parent == ONTOLOGY_DIR.resolve(strict=False)


def guard_ontology_write(
    target_path: Path,
    metta_block: str,
    *,
    inventory: Optional[RuntimeInventory] = None,
    schema_checked: bool = False,
    allow_curated: Optional[bool] = None,
    stack_names: Iterable[str] = (),
    ontology_dir: Optional[Path] = None,
    custom_dir: Optional[Path] = None,
) -> None:
    """Raise `OntologyWriteRefused` unless this append is safe to perform.

    Whatever the caller resolved, the target is re-checked here
    (`check_target_path`) and the block is scanned for executable code
    (`find_executable_code`), so a surface that skips the resolver, or a
    pipeline block that skips the schema gate, still cannot write outside the
    two directories, take a stack file's name, or plant a `!` expression.

    Parameters
    ----------
    schema_checked:
        True when the block was produced by the extraction pipeline, whose
        entries already passed `check_entry` individually. The block is still
        size-checked and still may not touch a curated file; re-running the
        vocabulary gate over the assembled block would only re-derive an answer
        already known.
    allow_curated:
        Overrides `PLN_ALLOW_CURATED_WRITES`, for tests and for a caller that
        has its own authorisation story.
    """
    check_target_path(
        target_path, stack_names=stack_names,
        ontology_dir=ontology_dir, custom_dir=custom_dir,
    )
    permitted = PLN_ALLOW_CURATED_WRITES if allow_curated is None else allow_curated
    if is_curated(target_path) and not permitted:
        raise OntologyWriteRefused(
            code="curated_file_is_read_only",
            message=(
                f"'{target_path.name}' is a curated ontology file: the rules, the "
                f"calibration constants and the evidence the service reasons from. "
                f"Appending to it changes every future answer for every caller, so "
                f"it is refused unless the operator sets PLN_ALLOW_CURATED_WRITES=1. "
                f"Write to a new file under {CUSTOM_ONTOLOGY_DIR.name}/ instead."
            ),
            status_code=403,
        )

    executable = find_executable_code(metta_block)
    if executable:
        raise OntologyWriteRefused(
            code="block_is_not_data",
            message=(
                "A written block holds data atoms only. This one asks the "
                "interpreter to execute something, or names an operation that acts "
                "on the interpreter, the atomspace or the host, so it was not written."
            ),
            findings=executable,
        )

    block_bytes = len(metta_block.encode("utf-8"))
    if block_bytes > PLN_MAX_APPLY_BYTES:
        raise OntologyWriteRefused(
            code="block_too_large",
            message=(
                f"metta_block is {block_bytes} bytes; at most {PLN_MAX_APPLY_BYTES} "
                f"per write."
            ),
        )

    existing = target_path.stat().st_size if target_path.exists() else 0
    if existing + block_bytes > PLN_MAX_KB_FILE_BYTES:
        raise OntologyWriteRefused(
            code="file_would_exceed_kb_cap",
            message=(
                f"'{target_path.name}' would reach {existing + block_bytes} bytes, "
                f"past the {PLN_MAX_KB_FILE_BYTES}-byte cap above which the runtime "
                f"stops loading a file (hyperon 0.2.10 aborts on large spaces). The "
                f"write is refused rather than silently removing the file from the "
                f"knowledge base. Split the entries across files."
            ),
        )

    if schema_checked:
        return

    # NOT `identifier_text=metta_block`. That parameter is for the caller's own
    # statement of where an entry came from — the paper's text on the extraction
    # path. Passing the block as its own provenance lets a `;;` header line
    # satisfy the mandatory-identifier rule, and a comment is not loaded into
    # the space, so nothing in the knowledge base would carry it. On this path
    # the block IS all there is, so the identifier has to be in an atom.
    findings = check_entry(metta_block, inventory=inventory)
    if findings:
        raise OntologyWriteRefused(
            code="block_failed_schema_gate",
            message=(
                "The block does not pass the same schema gate POST /ontology/expand "
                "applies, so it was not written. Each refusal below names the text "
                "that triggered it."
            ),
            findings=findings,
        )

"""Discover and assemble the complete application knowledge base.

Application sources live in kb/, build/ (generated data), and the custom
ontology directory. Legacy files in the repository root are also loaded.
Tests, examples and vendored interpreter libraries are outside this search.
core.pln_chainer loads pln_chainer.metta separately when PLN_CHAINER=pln.
"""
import logging
from pathlib import Path
from typing import Iterable

import config
from core.metta_runtime import petta_tokens, split_top_level_forms
from kb_layout import curated_metta_paths

_log = logging.getLogger(__name__)

# Files in CUSTOM_ONTOLOGY_DIR are written by callers (POST /ontology/apply, the expander) and every one of them is
# loaded into every query. So a custom file is loaded only when it is inert data: one holding a top-level `!`, a
# host-reaching or side-effecting operation, or a rule definition is left out with a warning, and so is one that takes
# the name of a curated file. This also covers a file written before the write gate learned to refuse code.
_WARNED: set[tuple[Path, str]] = set()


def _warn_once(path: Path, message: str) -> None:
    if (path, message) not in _WARNED:
        _WARNED.add((path, message))
        _log.warning("PLN knowledge base: %s", message)


def refuse_unsafe_custom_files(paths: list[Path], *, custom_dir: Path | None = None,
                               curated_names: Iterable[str] = ()) -> list[Path]:
    """`paths` minus every CUSTOM_ONTOLOGY_DIR file that is not inert data or that shares a curated file's name."""
    from ontology.expansion_schema import find_executable_code

    custom = (custom_dir or config.CUSTOM_ONTOLOGY_DIR).resolve(strict=False)
    curated = {name.lower() for name in curated_names}
    kept: list[Path] = []
    for path in paths:
        resolved = Path(path).resolve(strict=False)
        if not resolved.is_relative_to(custom):
            kept.append(path)
            continue
        if resolved.name.lower() in curated:
            _warn_once(resolved, f"ignoring {resolved}: a custom file may not take a curated file's name")
            continue
        try:
            text = resolved.read_text(encoding="utf-8")
        except OSError:
            continue
        reasons = [f"{f.code}: {f.detail}" for f in find_executable_code(text)]
        if _defines_rules(text):
            reasons.append("rule_definition: a custom file may not define or redefine a function (`=`)")
        if reasons:
            _warn_once(resolved, f"refusing to load {resolved}: it is not inert data (" + "; ".join(reasons[:5]) + ")")
            continue
        kept.append(path)
    return kept


def _defines_rules(text: str) -> bool:
    """Does any top-level form of `text` have `=` as its head? Every custom file is loaded into every query, so a
    definition there could redefine a curated function (e.g. evidence-confidence); the write gate refuses the same."""
    try:
        for start, end in split_top_level_forms(text):
            tokens = petta_tokens(text[start:end])
            if len(tokens) >= 2 and tokens[1][1] == "=":
                return True
    except Exception:          # unreadable as forms: find_executable_code reports it as unreadable_block
        return False
    return False


def full_kb_paths(additional: Iterable[Path] = ()) -> list[Path]:
    """Discover every application .metta file, without query or byte-size filters.

    Custom files pass `refuse_unsafe_custom_files` first.
    """
    generated = sorted((config.ONTOLOGY_DIR / "build").glob("*.metta"))
    sources = curated_metta_paths(config.ONTOLOGY_DIR) + generated
    custom = sorted(config.CUSTOM_ONTOLOGY_DIR.glob("*.metta"))
    paths = [path for path in [*sources, *custom] if path.name != "pln_chainer.metta"]
    # Explicit extra sources are supported by the ETL tools and callers too.
    unique = list(dict.fromkeys(p.resolve() for p in [*paths, *additional]))
    return refuse_unsafe_custom_files(unique, curated_names=[path.name for path in sources])


def default_ontology_names() -> list[str]:
    """Read the shared list of names used by prompt selection and write validation."""
    manifest = config.PROMPTS_DIR / "default_ontology_files.txt"
    names = [line.strip() for line in manifest.read_text(encoding="utf-8").splitlines()]
    return [name for name in names if name and not name.startswith("#")]


def default_ontology_selection(choices: list[str]) -> list[str]:
    """Choose the ordered prompt defaults from the files available to the caller."""
    return (
        [name for name in default_ontology_names() if name in choices]
        or [name for name in choices if "epistemic" in name.lower()]
        or choices[:1]
    )


def unique_fact_blocks(blocks: list[str]) -> list[str]:
    """Avoid counting sample/generated/injected copies of the same fact twice.

    Preserve rule clauses, executable forms, quoted string values and unparsed tails.
    Only identical facts/declarations are deduplicated, by their token sequence.
    Different values for the same relation remain distinct facts.
    """
    seen: set[str] = set()
    out = []
    for text in blocks:
        pieces = []
        last = 0
        for start, end in split_top_level_forms(text):
            form = text[start:end]
            tokens = petta_tokens(form)
            if form.startswith("!") or len(tokens) < 2 or tokens[1][1] == "=":
                continue
            key = " ".join(token for _, token in tokens)
            if key in seen:
                pieces.append(text[last:start])
                last = end
            else:
                seen.add(key)
        pieces.append(text[last:])
        out.append("".join(pieces))
    return out

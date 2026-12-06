"""Discover and assemble the complete application knowledge base.

Application sources live in kb/, build/ (generated data), and the custom
ontology directory. Legacy files in the repository root are also loaded.
Tests, examples and vendored interpreter libraries are outside this search.
core.pln_chainer loads pln_chainer.metta separately when PLN_CHAINER=pln.
"""
from pathlib import Path
from typing import Iterable

import config
from core.metta_runtime import petta_tokens, split_top_level_forms
from kb_layout import curated_metta_paths


def full_kb_paths(additional: Iterable[Path] = ()) -> list[Path]:
    """Discover every application .metta file, without query or byte-size filters."""
    paths = curated_metta_paths(config.ONTOLOGY_DIR)
    for directory in (config.ONTOLOGY_DIR / "build", config.CUSTOM_ONTOLOGY_DIR):
        paths.extend(sorted(directory.glob("*.metta")))
    paths = [path for path in paths if path.name != "pln_chainer.metta"]
    # Explicit extra sources are supported by the ETL tools and callers too.
    return list(dict.fromkeys(p.resolve() for p in [*paths, *additional]))


def default_ontology_selection(choices: list[str]) -> list[str]:
    """Choose the ordered prompt defaults from the files available to the caller."""
    manifest = config.PROMPTS_DIR / "default_ontology_files.txt"
    names = [line.strip() for line in manifest.read_text(encoding="utf-8").splitlines()]
    return (
        [name for name in names if name and not name.startswith("#") and name in choices]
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

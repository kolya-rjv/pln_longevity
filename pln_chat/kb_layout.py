"""Locate the repository's MeTTa sources without starting the application."""
from pathlib import Path


def curated_metta_paths(repo_root: Path) -> list[Path]:
    """Find curated sources in kb/ and any legacy files in the repository root."""
    paths = [*repo_root.glob("*.metta"), *(repo_root / "kb").rglob("*.metta")]
    return sorted((path for path in paths if path.is_file()), key=lambda path: (path.name, path))


def selectable_metta_files(repo_root: Path, custom_dir: Path) -> dict[str, Path]:
    """List prompt and browser files by their public basename."""
    files = {path.name: path for path in curated_metta_paths(repo_root)}
    reserved = {name.lower() for name in files}
    files.update(
        (path.name, path) for path in sorted(custom_dir.glob("*.metta"))
        if path.is_file() and path.name.lower() not in reserved
    )
    return files


def is_curated_metta_path(path: Path, repo_root: Path) -> bool:
    """Check the resolved location used by the ontology write gate."""
    resolved = path.resolve()
    root = repo_root.resolve()
    return resolved.parent == root or resolved.is_relative_to(root / "kb")

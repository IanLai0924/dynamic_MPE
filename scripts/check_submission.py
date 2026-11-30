#!/usr/bin/env python3
"""Check a submission copy for identifying content and nonportable artifacts.

This check reads files only. Additional identifying names or affiliations can be
supplied with repeated ``--forbid-term`` arguments. It does not certify anonymity
of binary figures; inspect those files and their metadata separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys
from typing import Any


FORBIDDEN_DIRECTORIES = {
    ".git", ".venv", "venv", "env", ".env", "__pycache__",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", ".ipynb_checkpoints",
    ".cache", ".tox", ".nox",
}
FORBIDDEN_FILES = {".DS_Store", ".env", ".git", "Thumbs.db"}
FORBIDDEN_SUFFIXES = {
    ".pyc", ".pyo", ".aux", ".bbl", ".blg", ".fls", ".fdb_latexmk",
}
TEXT_SUFFIXES = {
    ".py", ".md", ".rst", ".txt", ".json", ".toml", ".yaml", ".yml",
    ".csv", ".tsv", ".sh", ".bash", ".zsh", ".cfg", ".ini", ".html",
    ".htm", ".tex", ".bib", ".sql", ".r", ".jl", ".ipynb",
}
PATTERNS = (
    ("email address", re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)),
    ("repository URL", re.compile(
        r"(?:https?://(?:www\.)?github[.]com/[^\s\"'<>]+|"
        r"git@github[.]com:[^\s\"'<>]+)", re.I)),
    ("paper URL", re.compile(
        r"https?://(?:www\.)?arxiv[.]org/(?:abs|pdf|html)/[^\s\"'<>]+", re.I)),
    ("personal absolute path", re.compile(
        r"/(?:Users|home)/[^/\s\"'<>]+(?:/|\b)|"
        r"\b[A-Z]:[\\/](?:Users|Documents and Settings)[\\/][^\\/\s\"'<>]+", re.I)),
)


def relative(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def inspect_notebook(path: Path) -> list[str]:
    issues: list[str] = []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return ["cannot read notebook JSON"]
    if not isinstance(data, dict) or not isinstance(data.get("cells"), list):
        return ["invalid notebook structure"]
    metadata = data.get("metadata", {})
    if not isinstance(metadata, dict):
        issues.append("notebook metadata must be an object")
    else:
        if set(metadata) - {"kernelspec", "language_info"}:
            issues.append("notebook has nonessential metadata")
        kernel = metadata.get("kernelspec", {})
        if not isinstance(kernel, dict) or set(kernel) - {"display_name", "language", "name"}:
            issues.append("kernel metadata has nonessential fields")
        language = metadata.get("language_info", {})
        neutral_language_keys = {
            "name", "version", "file_extension", "mimetype", "codemirror_mode",
            "pygments_lexer", "nbconvert_exporter",
        }
        if not isinstance(language, dict) or set(language) - neutral_language_keys:
            issues.append("language metadata has nonessential fields")
    for index, cell in enumerate(data["cells"], 1):
        if not isinstance(cell, dict):
            issues.append(f"cell {index} is not an object")
            continue
        if cell.get("metadata", {}) != {}:
            issues.append(f"cell {index} has nonessential metadata")
        if cell.get("attachments"):
            issues.append(f"cell {index} contains embedded attachments")
        if cell.get("cell_type") == "code":
            if cell.get("outputs", []) != []:
                issues.append(f"cell {index} contains saved outputs")
            if cell.get("execution_count") is not None:
                issues.append(f"cell {index} has a saved execution count")
    return issues


def inspect_text(path: Path, forbidden_terms: list[str]) -> list[str]:
    issues: list[str] = []
    reported: set[str] = set()
    try:
        with path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                for description, pattern in PATTERNS:
                    if description not in reported and pattern.search(line):
                        issues.append(f"line {number}: {description}")
                        reported.add(description)
                folded = line.casefold()
                for term in forbidden_terms:
                    key = "term:" + term
                    if key not in reported and term in folded:
                        # Do not reproduce the identifying value in the report.
                        issues.append(f"line {number}: forbidden identifying term")
                        reported.add(key)
    except (OSError, UnicodeError):
        issues.append("cannot read expected UTF-8 text file")
    return issues


def manifest_records(data: Any) -> list[tuple[str, str]]:
    if not isinstance(data, dict):
        raise ValueError("manifest must be an object")
    entries = data.get("files")
    if isinstance(entries, dict):
        records = []
        for name, value in entries.items():
            digest = value.get("sha256") if isinstance(value, dict) else value
            records.append((name, digest))
        return records
    if isinstance(entries, list):
        records = []
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError("file entries must be objects")
            records.append((entry.get("path"), entry.get("sha256")))
        return records
    raise ValueError("manifest requires a files mapping or list")


def check_manifest(root: Path, manifest: Path) -> tuple[list[tuple[str, str]], int]:
    name = relative(root, manifest)
    issues: list[tuple[str, str]] = []
    verified = 0
    try:
        records = manifest_records(json.loads(manifest.read_text(encoding="utf-8")))
    except (OSError, UnicodeError, ValueError):
        return [(name, "cannot read source manifest file entries")], 0
    seen: set[str] = set()
    for entry, digest in records:
        if not isinstance(entry, str) or not isinstance(digest, str):
            issues.append((name, "file entry requires a relative path and SHA-256"))
            continue
        parts = PurePosixPath(entry)
        if parts.is_absolute() or ".." in parts.parts or "\\" in entry or ":" in entry:
            issues.append((name, "file entry has an unsafe path"))
            continue
        if entry in seen:
            issues.append((entry, "duplicate source manifest entry"))
            continue
        seen.add(entry)
        if not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            issues.append((entry, "invalid SHA-256 digest"))
            continue
        candidate = root.joinpath(*parts.parts)
        if not candidate.is_file() or candidate.is_symlink():
            issues.append((entry, "manifest file missing or is a symbolic link"))
            continue
        if any(parent.is_symlink() for parent in candidate.parents if parent != root):
            issues.append((entry, "manifest file passes through a symbolic link"))
            continue
        try:
            hasher = hashlib.sha256()
            with candidate.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    hasher.update(chunk)
        except OSError:
            issues.append((entry, "cannot read manifest file"))
            continue
        if hasher.hexdigest() != digest.lower():
            issues.append((entry, "source manifest hash mismatch"))
        else:
            verified += 1
    return issues, verified


def inspect(root: Path, forbidden_terms: list[str], manifest_name: str) -> tuple[list[tuple[str, str]], int, int]:
    issues: list[tuple[str, str]] = []
    count = 0
    # Walk explicitly so excluded directories are reported without descending
    # into local environments or repository history.
    pending = [root]
    while pending:
        directory = pending.pop()
        try:
            children = sorted(directory.iterdir(), key=lambda p: p.name)
        except OSError:
            issues.append((relative(root, directory), "cannot list directory"))
            continue
        for path in children:
            name = relative(root, path)
            if path.is_symlink():
                issues.append((name, "symbolic link is not portable"))
                continue
            if path.is_dir():
                if path.name in FORBIDDEN_DIRECTORIES or path.name.endswith(".egg-info"):
                    issues.append((name, "repository, cache, or environment directory"))
                else:
                    pending.append(path)
                continue
            if not path.is_file():
                issues.append((name, "unsupported filesystem entry"))
                continue
            count += 1
            suffix = path.suffix.lower()
            if path.name in FORBIDDEN_FILES or suffix in FORBIDDEN_SUFFIXES:
                issues.append((name, "local environment or build artifact"))
            if path.name.startswith(".env."):
                issues.append((name, "local environment file"))
            if (suffix in {".tex", ".bib"} and path.parts[len(root.parts)] != "tables") or re.search(
                r"(?:submission|manuscript)[_-]author|author[_-](?:version|manuscript)", path.name, re.I
            ):
                issues.append((name, "manuscript or author-version file"))
            if suffix == ".ipynb":
                issues.extend((name, item) for item in inspect_notebook(path))
            if suffix in TEXT_SUFFIXES or not suffix or path.name.startswith("."):
                issues.extend((name, item) for item in inspect_text(path, forbidden_terms))
    manifest = root / manifest_name
    verified = 0
    if manifest.exists():
        manifest_issues, verified = check_manifest(root, manifest)
        issues.extend(manifest_issues)
    return issues, count, verified


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--forbid-term", action="append", default=[], metavar="TEXT",
                        help="reject an identifying name or affiliation (repeatable)")
    parser.add_argument("--manifest", default="reproducibility/source_manifest.json", metavar="RELATIVE_PATH",
                        help="optional source-hash manifest within the submission")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if not root.is_dir():
        parser.error("submission directory does not exist")
    manifest_parts = PurePosixPath(args.manifest)
    if manifest_parts.is_absolute() or ".." in manifest_parts.parts or "\\" in args.manifest or ":" in args.manifest:
        parser.error("manifest path must stay within the submission directory")
    terms = [term.casefold() for term in args.forbid_term if term.strip()]
    issues, count, verified = inspect(root, terms, args.manifest)
    for name, description in sorted(set(issues)):
        print(f"FAIL {name}: {description}")
    if issues:
        print(f"Submission check failed: {len(set(issues))} issue(s) in {count} files.")
        return 1
    print(f"Submission check passed: {count} files; {verified} source hashes verified.")
    if not (root / args.manifest).exists():
        print("No source manifest was supplied; hash verification was skipped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

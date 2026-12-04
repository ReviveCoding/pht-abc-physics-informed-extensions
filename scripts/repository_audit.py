from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "SOURCE_MANIFEST.sha256"

SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "dist",
    "build",
    "results",
    "checkpoints",
    "release_assets",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
}
SKIP_SUFFIXES = {
    ".pyc",
    ".pyo",
    ".so",
    ".dll",
    ".zip",
    ".tar",
    ".gz",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
}
TEXT_SUFFIXES = {
    "",
    ".py",
    ".md",
    ".json",
    ".csv",
    ".txt",
    ".toml",
    ".yaml",
    ".yml",
    ".cff",
    ".gitignore",
    ".sha256",
}

PROVENANCE_SIGNATURES = {
    "60965168ce762e949600281ba6d01fee136e5b6e8257b1f216f9025ed324474c",
    "7d3194f79e645c42e4396dda38be04766810ec6a00d00aced3ffc2a0a1f1a9ef",
    "57de4cf40144bdf7d00010f2f5557a7d642c2b9705309bfade167dd313e2ca93",
    "487b91042c7cf27a19e23ea8699f5f354b1a0c3af9e418138dc6150d830f970d",
    "9c26adb26ee86916ba8aaa7944adeb4ae19e099344af4f923537054650672579",
    "c70eca6b0f88f44d81a41311647e50fda1ac454ec04ffd442b0eb4743a993131",
    "c857d09db23e6822e3600bc06ad8d58f92ed62bc8efd81c753f77048662cb97d",
    "5d72436256ada53828b51895a94bb8489e9f1ac4fe937a8024ef1594e7045ff6",
    "3ea125d0bff386e6754b3782b300016fc79a9cf8f8669c0a5c3db64467ddb681",
    "e16202309c92180728dd7fd1c59f16004a6d5ee245538c28d2a9a22edf2dd2ab",
    "3c05e0dd8ce331e0f88d615fa58c83c198b07dca2d80a9c8504cd7fbdcd0294f",
    "847297109d0dfc1961d398a5afb6078e89deaf1d9b2c67d18c134a1362717bef",
    "6f30a1ecee108e5a4c5392afe3a2b7b3c7c543f7416b4f58450a32edafe42c60",
    "e9acff1bccde0d17e96bc51e76ed1b553985518a9a487233a91a0070f9d4b1e8",
    "7b03a49a51a9a779889f695311660878079a6ef99986066f1771ef2747d43443",
}
LOCAL_MARKERS = tuple(
    bytes(values).decode("utf-8")
    for values in (
        [47, 109, 110, 116, 47, 100, 97, 116, 97],
        [47, 119, 111, 114, 107, 115, 112, 97, 99, 101, 47, 115, 99, 114, 97, 116, 99, 104],
        [115, 97, 110, 100, 98, 111, 120, 58, 47],
        [99, 58, 92, 117, 115, 101, 114, 115, 92],
        [101, 58, 92, 112, 114, 111, 106, 101, 99, 116],
        [101, 58, 92, 103, 105, 116, 104, 117, 98],
    )
)
SECRET_PATTERNS = (
    re.compile(r"gh[pousr]_[A-Za-z0-9_]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
)
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def digest_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def contains_provenance_marker(text: str) -> bool:
    tokens = TOKEN_PATTERN.findall(text.lower())
    for size in range(1, 5):
        for index in range(0, len(tokens) - size + 1):
            if digest_text(" ".join(tokens[index : index + size])) in PROVENANCE_SIGNATURES:
                return True
    return False


def inventory() -> tuple[list[Path], list[str]]:
    files = []
    problems = []
    for parent, directories, children in os.walk(ROOT, followlinks=False):
        if ".git" in directories:
            directories.remove(".git")
        for name in directories:
            if name in {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}:
                problems.append(f"Cache directory: {(Path(parent) / name).relative_to(ROOT)}")
        for name in children:
            path = Path(parent) / name
            rel = path.relative_to(ROOT)
            if ".git" in rel.parts or not path.is_file():
                continue
            suffix = path.suffix.lower()
            if suffix in {".pyc", ".pyo", ".log"}:
                problems.append(f"Generated or environment-specific file: {rel}")
            if suffix in SKIP_SUFFIXES or rel.as_posix() == MANIFEST.name:
                continue
            if not any(part in SKIP_DIRS or part.endswith(".egg-info") for part in rel.parts):
                files.append(path)
    return sorted(files, key=lambda path: path.relative_to(ROOT).as_posix()), problems


def tracked_files() -> list[Path]:
    return inventory()[0]


def write_manifest(files: list[Path] | None = None) -> None:
    lines = []
    for path in files if files is not None else tracked_files():
        rel = path.relative_to(ROOT).as_posix()
        lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {rel}")
    MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify_manifest(files: list[Path] | None = None) -> list[str]:
    if not MANIFEST.exists():
        return ["SOURCE_MANIFEST.sha256 is missing."]

    problems: list[str] = []
    expected: dict[str, str] = {}
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split("  ", 1)
        expected[rel] = digest

    actual = {path.relative_to(ROOT).as_posix(): path for path in (files if files is not None else tracked_files())}
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing:
        problems.append("Manifest paths missing from tree: " + ", ".join(missing[:10]))
    if extra:
        problems.append("Tree paths missing from manifest: " + ", ".join(extra[:10]))

    for rel, path in actual.items():
        if expected.get(rel) != hashlib.sha256(path.read_bytes()).hexdigest():
            problems.append(f"Digest mismatch: {rel}")
    return problems


def scan_text(files: list[Path] | None = None) -> list[str]:
    problems: list[str] = []
    for path in files if files is not None else tracked_files():
        if path.suffix.lower() not in TEXT_SUFFIXES and path.name not in {"LICENSE", "Dockerfile"}:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        rel = path.relative_to(ROOT).as_posix()
        lower = text.lower()
        if contains_provenance_marker(text) or contains_provenance_marker(rel):
            problems.append(f"Provenance marker in {rel}")
        for marker in LOCAL_MARKERS:
            if marker in lower:
                problems.append(f"Local path marker in {rel}")
        for pattern in SECRET_PATTERNS:
            if pattern.search(text):
                problems.append(f"Possible credential in {rel}")
    return problems


def scan_tree() -> list[str]:
    return inventory()[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit repository content and source manifest.")
    parser.add_argument("--write-manifest", action="store_true")
    args = parser.parse_args()

    files, tree_problems = inventory()
    if args.write_manifest:
        write_manifest(files)

    problems = tree_problems + scan_text(files) + verify_manifest(files)
    if problems:
        for problem in problems:
            print(problem, file=sys.stderr)
        return 1

    print(f"Repository audit passed for {len(files)} manifested files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


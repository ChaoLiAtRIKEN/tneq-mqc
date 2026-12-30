"""Offline checks on tracked files, all reachable Git objects, wheel and sdist."""

import argparse
import re
import subprocess
import tarfile
import zipfile
from pathlib import Path

RULES = {
    "credential literal": rb"""(?i)\b(?:mqc3_client_token|api[_-]?key|access[_-]?token|password|secret[_-]?key)\b['"]?\s*[:=]\s*['"]?[-+a-z0-9_/.=]{10,}""",
    "bearer header": rb"(?i)bearer\s+[a-z\d._~+/-]{12,}",
    "private key": rb"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "provider token": rb"(?:gh[pousr]_[a-zA-Z0-9]{24,}|github_pat_\w{32,}|AKIA[A-Z0-9]{16}|sk-[a-zA-Z0-9_-]{24,})",
    "JWT": rb"eyJ[\w-]{8,}\.eyJ[\w-]{8,}\.[\w-]{8,}",
    "private path": rb"/(?:home|projects|Users|scratch)/[a-zA-Z\d_.-]+/",
}


def inspect_bytes(data):
    return [label for label, pattern in RULES.items() if re.search(pattern, data)]


def git(*args):
    return subprocess.check_output(["git", *args])


def entry_prefix(name):
    """Check the name before reading the file and include it in the pattern scan."""
    path = Path(name.replace("\\", "/").lower())
    if path.is_absolute() or ".." in path.parts:
        raise SystemExit("unexpected path in release")
    if any(
        part in {".deps", ".git", ".secrets", "secrets", "__pycache__", "raw_shots", "receipts"}
        or part.startswith((".venv", ".env", "mqc3_client_token", "credentials.", "job_id"))
        for part in path.parts
    ) or path.suffix in {".env", ".key", ".pem", ".p12", ".pb", ".pbtxt", ".npy", ".npz"}:
        raise SystemExit("private file or local dependency included in release")
    return name.encode() + b"\n"


def tracked():
    root = Path(__file__).resolve().parents[1]
    git_root = Path(git("rev-parse", "--show-toplevel").decode().strip()).resolve()
    if Path.cwd().resolve() != root or git_root != root:
        raise SystemExit("run the audit at the root of the standalone Git checkout")
    for raw in git("ls-files", "-z").split(b"\0"):
        if raw:
            name = raw.decode()
            path = Path(name)
            if path.is_symlink() or not path.resolve().is_relative_to(root):
                raise SystemExit("unexpected link in tracked files")
            yield entry_prefix(name) + path.read_bytes()


def history():
    objects = git("rev-list", "--objects", "--all", "--no-object-names").splitlines()
    if not objects:
        raise ValueError("history check requires at least one local commit")
    for object_id in objects:
        yield git("cat-file", "-p", object_id.decode())


def members(path):
    if path.name.endswith(".whl"):
        with zipfile.ZipFile(path) as archive:
            for item in archive.infolist():
                yield entry_prefix(item.filename) + archive.read(item)
    elif path.name.endswith(".tar.gz"):
        with tarfile.open(path, "r:gz") as archive:
            for item in archive:
                if item.issym() or item.islnk():
                    raise ValueError("unexpected link in source archive")
                if item.isfile():
                    yield entry_prefix(item.name) + archive.extractfile(item).read()
    else:
        raise ValueError("expected .whl or .tar.gz")


def scan(kind, entries):
    count = 0
    for count, entry in enumerate(entries, 1):
        found = inspect_bytes(entry)
        if found:
            # Never echo matched content, filenames or source lines.
            raise SystemExit(f"{kind} entry {count} flagged for {', '.join(found)}")
    if count == 0:
        raise ValueError(f"empty {kind} scan")
    print(f"Checked {count} {kind} entries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dist", type=Path)
    parser.add_argument(
        "--artifacts-only", action="store_true", help="skip Git checks outside a checkout"
    )
    args = parser.parse_args()
    if not args.artifacts_only:
        scan("working tree", tracked())
        scan("Git history", history())
    for pattern in ("*.whl", "*.tar.gz"):
        files = list(args.dist.glob(pattern))
        if not files:
            raise SystemExit(f"missing {pattern}")
        for archive in files:
            scan(pattern, members(archive))

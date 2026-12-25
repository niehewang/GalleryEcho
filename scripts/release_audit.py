"""Conservative text-only tree audit with optional local Git history inspection."""

import argparse
from pathlib import Path
import re
import subprocess

BASE = Path(__file__).resolve().parents[1]
MAX_BYTES = 1_000_000
REQUIRED = {
    "README.md",
    "CITATION.cff",
    "SECURITY.md",
    "requirements.txt",
    ".gitignore",
    ".github/workflows/checks.yml",
    "scripts/release_audit.py",
    "galleryecho/__init__.py",
    "results/reference.csv",
    "results/credits.csv",
    "results/lineage.csv",
    "results/operating.csv",
}
POLICY = {
    "private key": r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----",
    "token": r"(?:gh[pousr]_|github_pat_|hf_|glpat-|sk-)[A-Za-z0-9_-]{20,}|(?:AKIA|ASIA)[A-Z0-9]{16}|AIza[\w-]{35}",
    "credential": r"""(?:api[_-]?key|secret|access[_-]?token|password|authorization)\s*['"]?\s*[:=]\s*['"]?\S{6,}|Bearer\s+\S{10,}|https?://[^/\s@]+:[^/\s@]+@""",
    "private path": r"""(?:(?<![a-zA-Z])[A-Za-z]:[\\/]|\\\\\w+[\\/]|(?:^|[\s"'=])/(?:mnt|home|data|users|root|private|media|tmp|workspace|srv|opt)/)""",
    "host": r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])|(?:\bssh\s+|proxyjump\s+|hostname\s+|[s]ftp://|\.[i]nternal\b|(?:https?://|@)[A-Za-z0-9.-]+\.local\b|localhost:\d+|\w+@[\w.-]+:)",
    "private link": r"(?:drive|docs)\.google\.com|(?:dropbox|sharepoint|onedrive)\.com|1drv\.ms|[?&](?:signature|token|key|sig)=",
    "internal notes": r"(?:research[ _-]os|hand[o]ff|(?:current[ _-]decision|next[ _-]action|project[ _-]state|idea[ _-]decision|experiment[ _-]execution|paper[ _-]writing))\b",
    "editorial metadata": r"(?:\bt(?:mm|pami|dsc|ifs|sc|ip|csvt)\b|ieee\s+transactions|submitted\s+to|under\s+review|targeting\s+|manuscript\s+for|reviewer\s+response|cover\s+letter|\u6295\u7a3f|\u5ba1\u7a3f)",
}
RULES = [(tag, re.compile(expr, re.IGNORECASE | re.MULTILINE)) for tag, expr in POLICY.items()]
ALLOWED = re.compile(
    r"(?:[\w.-]+(?:/[\w.-]+)*\.(?:md|py|cff|yml)|requirements\.txt|\.gitignore|results/(?:credits|lineage|operating|reference)\.csv)$"
)
unsafe_names = re.compile(
    r"(?:^|/)(?:\.env\b|id_(?:rsa|ed25519)|__pycache__|raw|cache|private|weights|checkpoints?|\.ssh|\.aws)(?:[./]|$)",
    re.I,
)
errors = set()


def check_string(label, text):
    for category, rule in RULES:
        if rule.search(text):
            errors.add((label, category))


def check_name(name):
    if not ALLOWED.fullmatch(name) or unsafe_names.search(name):
        errors.add(("path", "unrecognized artifact"))
    check_string("path", name)


def check_content(label, body):
    if len(body) > MAX_BYTES or b"\0" in body:
        errors.add((label, "binary or oversized file"))
        return
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError:
        errors.add((label, "non UTF-8 data"))
        return
    check_string(label, text)


def tree():
    files = set()
    for p in BASE.rglob("*"):
        rel = p.relative_to(BASE)
        if rel.parts[0] == ".git":
            continue
        if p.is_symlink():
            errors.add(("tree", "symlink"))
            continue
        if not p.is_file():
            continue
        name = rel.as_posix()
        check_name(name)
        files.add(name)
        if p.stat().st_size > MAX_BYTES:
            errors.add(("tree", "oversized artifact"))
        else:
            check_content("tree", p.read_bytes())
    if not REQUIRED.issubset(files):
        errors.add(("tree", "required files missing"))
    readme = (BASE / "README.md").read_text(encoding="utf-8")
    citation = (BASE / "CITATION.cff").read_text(encoding="utf-8")
    if "No software license" not in readme or re.search("^license:", citation, re.M):
        errors.add(("documentation", "check rights declarations"))
    for name in ("CITATION.cff", "SECURITY.md"):
        if name not in readme:
            errors.add(("documentation", "missing documentation link"))
    print(f"Checked {len(files)} working-tree files")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=BASE)


def history():
    if Path(git("rev-parse", "--show-toplevel").decode().strip()).resolve() != BASE:
        raise RuntimeError("Run inside the standalone project repository")
    if git("rev-parse", "--is-shallow-repository").strip() != b"false":
        raise RuntimeError("Fetch full history before scanning")
    check_content("references", git("for-each-ref", "--format=%(refname)"))
    for ref in git(
        "for-each-ref", "--format=%(objecttype) %(objectname)", "refs/tags"
    ).splitlines():
        kind, oid = ref.decode().split()
        if kind == "tag":
            check_content("tag", git("cat-file", "tag", oid))
    seen = set()
    commits = git("rev-list", "--all", "HEAD").decode().splitlines()
    for sha in commits:
        check_content("commit", git("show", "--no-patch", "--format=%B", sha))
        for item in git("ls-tree", "-rlz", sha).split(b"\0"):
            if not item:
                continue
            meta, name = item.split(b"\t", 1)
            mode, kind, oid, size = meta.decode().split()
            check_name(name.decode("utf-8"))
            if kind != "blob" or mode not in {"100644", "100755"} or int(size) > MAX_BYTES:
                errors.add(("history", "unsupported artifact"))
                continue
            if oid not in seen:
                check_content("history", git("cat-file", "blob", oid))
                seen.add(oid)
    print(f"Checked {len(commits)} commits and {len(seen)} distinct files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", action="store_true")
    options = parser.parse_args()
    tree()
    if options.history:
        history()
    for label, category in sorted(errors):
        print(label, category)
    if errors:
        raise SystemExit(1)
    print("No policy matches detected")

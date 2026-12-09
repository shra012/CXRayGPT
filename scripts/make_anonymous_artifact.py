#!/usr/bin/env python3
"""Build the anonymized review artifact (double-blind) from the committed tree.

Takes ``git archive HEAD`` (tracked files only: no data/, runs/, logs/, weights, CSVs, git history), drops files
that identify the authors or are not part of the artifact, replaces identifying strings in every text file, then
re-scans the result and refuses to write the zip if any identifying term is left.

Adds provenance/: the git-ignored access logs (metadata only) and commit history without author fields.
Output: artifact/CXRayGPT-anonymous.zip (git-ignored) and artifact/MANIFEST.txt.
Usage: python scripts/make_anonymous_artifact.py
"""
from __future__ import annotations

import io
import re
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "artifact"
ZIP = OUT_DIR / "CXRayGPT-anonymous.zip"
ROOT = "CXRayGPT-anonymous"

# files and folders left out: author names inside binary documents, assistant/workflow notes
EXCLUDE = (
    "Experimental_Revision_Plan.docx",                         # docx metadata: author name
    "docs/CXRayGPT_Revision_Status_Report_",                   # every dated status report: author names, university
    "CLAUDE.md", ".claude/",                                   # local workflow notes
    "scripts/make_anonymous_artifact.py",                      # lists the masked terms
    "artifact/",                                               # earlier builds of this artifact
)
# ordered replacements (regex, replacement); case-insensitive
REPLACE = [
    (r"https?://github\.com/shra012/CXRayGPT(\.git)?", "<anonymized repository>"),
    (r"git@github\.com:shra012/CXRayGPT(\.git)?", "<anonymized repository>"),
    (r"/home/shravan", "/home/user"),
    (r"/home/shra012", "/home/user"),
    (r"shra012", "anon"),
    (r"SJSUADI", "host"),
    (r"\bSJSU\b", "university"),
    (r"data-266", "project"),
    (r"Group3-", "Group-"),
    (r"Professor status report", "Status report"),
]
# terms that must not remain anywhere (refs.bib may cite Masum as an author of a cited paper)
FORBIDDEN = ["shravan", "shra012", "nagarajan", "durairajalu", "shreyas", "sjsu", "san jos", "data-266",
             "gmail", "masum", "mohammad"]
ALLOW = {("paper/refs.bib", "masum")}


def is_text(b: bytes) -> bool:
    if b"\x00" in b[:8192]:
        return False
    try:
        b.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


def main() -> int:
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    if dirty:
        print("note: uncommitted changes are not included (artifact = HEAD)", file=sys.stderr)
    tar = subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar", "HEAD"], capture_output=True,
                         check=True).stdout
    files, dropped, changed, binary = {}, [], 0, []
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        for m in t.getmembers():
            if not m.isfile():
                continue
            if any(m.name == e or m.name.startswith(e) for e in EXCLUDE):
                dropped.append(m.name)
                continue
            b = t.extractfile(m).read()
            if is_text(b):
                s = b.decode("utf-8")
                s2 = s
                for pat, rep in REPLACE:
                    s2 = re.sub(pat, rep, s2, flags=re.I)
                changed += s2 != s
                b = s2.encode("utf-8")
            else:
                binary.append(m.name)
            files[m.name] = b
    # provenance not in the git tree: access logs (git-ignored CSVs, metadata only) and commit history without authors
    for log in ("experiments/test_access_log.csv", "experiments/exp4_holdout_access_log.csv",
                "experiments/experiment7/external_access_log.csv", "experiments/experiment7/external_access_log_seeds.csv"):
        files[f"provenance/access_logs/{log.replace('/', '__')}"] = (REPO / log).read_bytes()
    git = lambda *a: subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True, check=True).stdout  # noqa: E731
    files["provenance/git_log.tsv"] = ("hash\tcommitted\tsubject\n" + git("log", "--format=%h%x09%cI%x09%s")).encode()
    pat = re.compile(r"(FREEZE|AMENDMENT|DEVIATIONS|G_ACCESS|PROTOCOL)[^/]*\.(md|json)$", re.I)
    rows = ["file\tfirst_commit\tcommitted\tlast_commit\tlast_committed"]
    for f in sorted(n for n in files if pat.search(n)):
        hist = git("log", "--follow", "--format=%h%x09%cI", "--", f).split("\n")
        hist = [h for h in hist if h]
        if hist:
            rows.append(f"{f}\t{hist[-1]}\t{hist[0]}")
    files["provenance/freeze_commits.tsv"] = ("\n".join(rows) + "\n").encode()
    files["provenance/README.md"] = (
        "Provenance for review. `access_logs/`: every guard-logged test access (MIMIC test, MS-CXR pool, Exp 7 external, "
        "seed-amendment external); metadata only. `freeze_commits.tsv`: first and last commit (hash, UTC-offset time) of "
        "each analysis freeze, protocol, amendment, access gate and deviation log; a freeze's first commit precedes its "
        "experiment's first logged test access. `git_log.tsv`: full commit history (hash, time, subject; author fields "
        f"removed). Built from commit {head}.\n").encode()
    problems = []
    for name, b in files.items():
        if name.lower().endswith((".png", ".jpg", ".jpeg")):   # compressed pixels: scan metadata, not raw bytes
            from PIL import Image
            info = Image.open(io.BytesIO(b)).info
            low = " ".join(str(v) for v in info.values()).lower()
        else:
            low = (b.decode("utf-8", "ignore") if name not in binary else b.decode("latin-1")).lower()
        for term in FORBIDDEN:
            if term in low and (name, term) not in ALLOW:
                problems.append(f"{name}: {term}")
    for name in binary:                                  # zip-based office files: check their XML text too
        if name.endswith((".docx", ".pptx", ".xlsx")):
            z = zipfile.ZipFile(io.BytesIO(files[name]))
            low = " ".join(z.read(n).decode("utf-8", "ignore") for n in z.namelist() if n.endswith(".xml")).lower()
            problems += [f"{name}: {t}" for t in FORBIDDEN if t in low]
    if problems:
        print("REFUSED: identifying terms remain:\n  " + "\n  ".join(sorted(set(problems))[:50]), file=sys.stderr)
        return 1
    OUT_DIR.mkdir(exist_ok=True)
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(files):
            z.writestr(f"{ROOT}/{name}", files[name])
    man = [f"source commit: {head}", f"files: {len(files)}", f"text files rewritten: {changed}",
           f"binary files (unchanged, scanned): {len(binary)}", "excluded:"] + [f"  {d}" for d in dropped]
    (OUT_DIR / "MANIFEST.txt").write_text("\n".join(man) + "\n")
    print("\n".join(man[:4]) + f"\nexcluded: {len(dropped)}\nwrote {ZIP.relative_to(REPO)} ({ZIP.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

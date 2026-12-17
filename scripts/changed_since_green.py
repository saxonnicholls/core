#!/usr/bin/env python3
#
#  changed_since_green.py
#  snicholls-core
#
#  Copyright 2010-2026 Saxon Herschel Nicholls
#
#  The incremental gate's selection: what changed since the last commit CI passed, and what that reaches.
#
#  Prints the value for -DSNICHOLLS_CORE_ONLY: a ';'-separated list of repository paths, being every header changed
#  or including (directly or not) a changed header, and every test, demo, benchmark and compile-fail case that is
#  changed or includes one of those headers. Prints ALL when the change reaches beyond headers, tests, demos and
#  benchmarks (CMake, scripts, fixtures, third_party, the CI): then everything must run.
#
#  The base is, in order: --base <rev>; the head of the last successful CI run on main (gh); the latest tag.
#  Uncommitted changes count, unless --to <rev> names the other end. A release's version bump (the VERSION line of
#  CMakeLists.txt, the version of the vcpkg port) reaches nothing. --explain prints the base and the selection, one
#  path a line, to stderr.
#
#  scripts/changed_since_green.py [--base <rev>] [--to <rev>] [--explain]
#

import argparse
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
INCLUDE = re.compile(r'^\s*#\s*include\s*[<"](snicholls/core/[^>"]+)[>"]', re.M)
# Paths whose change cannot reach anything but its own reports
QUIET = re.compile(r"^(docs/.*\.md|[^/]+\.md|BENCHMARKS\.md|internal/.*)$")
SELECTABLE = ("include/snicholls/core/", "tests/", "demos/", "benchmarks/")


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True).stdout


def last_green():
    try:
        out = subprocess.run(
            ["gh", "run", "list", "--workflow", "ci.yml", "--branch", "main", "--status", "success", "--limit", "1",
             "--json", "headSha"], cwd=ROOT, check=True, capture_output=True, text=True, timeout=30).stdout
        runs = json.loads(out)
        if runs:
            sha = runs[0]["headSha"]
            git("cat-file", "-e", sha + "^{commit}")   # present here
            return sha, "last green CI on main"
    except (OSError, subprocess.SubprocessError, ValueError, KeyError):
        pass
    return git("describe", "--tags", "--abbrev=0").strip(), "latest tag (no CI result reachable)"


# Files whose change reaches nothing when every changed line is of one kind: the release's version line, or a
# test, demo or benchmark registered (the registered file is itself a change, and selected as one)
LINE_ONLY = {
    "CMakeLists.txt": re.compile(r"^\s*VERSION \d+\.\d+\.\d+\s*$"),
    "vcpkg/ports/snicholls-core/vcpkg.json": re.compile(r'^\s*"version": "\d+\.\d+\.\d+",?\s*$'),
    "tests/CMakeLists.txt": re.compile(r"^\s*[\w/]+_test\.cpp\)?\s*$"),
    "demos/CMakeLists.txt": re.compile(r"^snicholls_core_add_demo\(\w+ [\w/]+\.cpp\)\s*$"),
    "benchmarks/CMakeLists.txt": re.compile(r"^snicholls_core_add_benchmark\(\w+ [\w/]+\.cpp\)\s*$"),
}


def changed_files(base, to):
    span = [base, to] if to else [base]
    files = set(git("diff", "--name-only", *span).split())            # committed since base, and uncommitted
    if not to:
        files |= set(git("ls-files", "--others", "--exclude-standard").split())
    for f, line in LINE_ONLY.items():
        if f in files:
            diff = git("diff", "-U0", *span, "--", f).splitlines()
            body = [d[1:] for d in diff if d[:1] in "+-" and not d.startswith(("+++", "---"))]
            if body and all(line.match(b) for b in body):
                files.discard(f)
    return sorted(files)


def includes(path):
    try:
        return set(INCLUDE.findall((ROOT / path).read_text(errors="replace")))
    except OSError:
        return set()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base")
    ap.add_argument("--to")
    ap.add_argument("--explain", action="store_true")
    args = ap.parse_args()

    base, why = (args.base, "--base") if args.base else last_green()
    changed = changed_files(base, args.to)
    say = (lambda *a: print(*a, file=sys.stderr)) if args.explain else (lambda *a: None)
    say(f"base {base[:12]} ({why}); {len(changed)} files changed")

    reaching = [f for f in changed if (not f.startswith(SELECTABLE) or f in LINE_ONLY) and not QUIET.match(f)]
    reaching += [f for f in changed if f.startswith("tests/fixtures/")]
    if reaching:
        say("everything runs: " + ", ".join(reaching[:8]) + (" ..." if len(reaching) > 8 else ""))
        print("ALL")
        return 0

    tracked = git("ls-files", "include", "tests", "demos", "benchmarks").split()
    headers = [f for f in tracked if f.endswith(".hpp") and f.startswith("include/")]
    # every header reached: the changed ones, then whatever includes a reached one, to a fixed point
    reached = {f[len("include/"):] for f in changed if f.startswith("include/") and f.endswith(".hpp")}
    incl = {h[len("include/"):]: includes(h) for h in headers}
    grew = True
    while grew:
        grew = False
        for h, inc in incl.items():
            if h not in reached and inc & reached:
                reached.add(h)
                grew = True

    selected = {"include/" + h for h in reached if (ROOT / "include" / h).exists()}
    for f in tracked:
        if f.startswith(("tests/", "demos/", "benchmarks/")) and f.endswith(".cpp"):
            if f in changed or includes(f) & reached:
                selected.add(f)
    selected = sorted(selected)
    for f in selected:
        say("  " + f)
    say(f"{len(selected)} paths selected")
    print(";".join(selected))
    return 0


if __name__ == "__main__":
    sys.exit(main())

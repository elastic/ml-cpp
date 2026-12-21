#!/usr/bin/env python3
# Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
# or more contributor license agreements. Licensed under the Elastic License
# 2.0 and the following additional limitation. Functionality enabled by the
# files subject to the Elastic License 2.0 may only be used in production when
# invoked by an Elasticsearch process with a license key installed that permits
# use of machine learning features. You may not use this file except in
# compliance with the Elastic License 2.0 and the foregoing additional
# limitation.
"""Summarise a gcovr JSON report, counting each source line once.

gcovr writes one record per template instantiation of a line, and its own
totals count those records. For template-heavy headers that inflates the number
of lines several fold (a 725 line header can be reported as 7,800 lines) and
makes the coverage look far lower than it is. Here a line counts as covered if
any of its records ran, which matches gcovr for plain .cc files.

Usage:
    python3 dev-tools/coverage_summary.py coverage.json [--base GIT_REF] [--top N]

With --base the report also lists the lines changed since the merge base with
GIT_REF (git diff -U0) and whether they were executed. This needs to run in the
source tree the report was made from.
"""
import argparse
import collections
import json
import re
import subprocess
import sys


def line_coverage(report):
    """Return {file: {line number: max hit count}} for executable lines."""
    result = {}
    for f in report["files"]:
        lines = {}
        for record in f["lines"]:
            if record.get("gcovr/noncode"):
                continue
            n = record["line_number"]
            lines[n] = max(lines.get(n, 0), record["count"])
        result[f["file"]] = lines
    return result


def group(path, depth):
    parts = path.split("/")
    return "/".join(parts[:depth]) if len(parts) > depth else "/".join(parts[:-1]) or "."


def percent(hit, total):
    return 100.0 * hit / total if total else 0.0


def changed_lines(base):
    merge_base = subprocess.check_output(["git", "merge-base", "HEAD", base], universal_newlines=True).strip()
    diff = subprocess.check_output(["git", "diff", "-U0", merge_base, "--", "lib", "include", "bin"], universal_newlines=True)
    changed, current = collections.defaultdict(list), None
    for line in diff.split("\n"):
        if line.startswith("+++ b/"):
            current = line[6:]
        m = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", line)
        if m and current:
            start, count = int(m.group(1)), int(m.group(2) if m.group(2) is not None else 1)
            changed[current] += range(start, start + count)
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("report", help="gcovr --json report")
    parser.add_argument("--base", help="git ref to compare with; also report coverage of the changed lines")
    parser.add_argument("--top", type=int, default=10, help="how many of the least covered files to list")
    parser.add_argument("--depth", type=int, default=3, help="path components to group directories by")
    args = parser.parse_args()

    with open(args.report) as stream:
        coverage = line_coverage(json.load(stream))

    total = hit = 0
    groups = collections.defaultdict(lambda: [0, 0, 0])
    files = []
    for path, lines in coverage.items():
        n, h = len(lines), sum(1 for c in lines.values() if c > 0)
        total, hit = total + n, hit + h
        g = groups[group(path, args.depth)]
        g[0] += n
        g[1] += h
        g[2] += 1
        files.append((path, n, h))

    print(f"Lines: {hit} of {total} covered ({percent(hit, total):.1f}%) in {len(files)} files")
    print("\nBy directory:")
    for name, (n, h, count) in sorted(groups.items()):
        print(f"  {name:<34} {count:>4} files {n:>7} lines {percent(h, n):6.1f}%")
    print(f"\nLeast covered files with at least 50 lines:")
    for path, n, h in sorted((f for f in files if f[1] >= 50), key=lambda f: f[2] / f[1])[:args.top]:
        print(f"  {path:<60} {n:>6} lines {percent(h, n):6.1f}%")

    if args.base:
        changed = changed_lines(args.base)
        print(f"\nChanged lines since the merge base with {args.base}:")
        total_n = total_h = 0
        for path, numbers in sorted(changed.items()):
            if "/unittest/" in path or path not in coverage:
                continue
            executable = [n for n in numbers if n in coverage[path]]
            missed = [n for n in executable if coverage[path][n] == 0]
            if not executable:
                continue
            total_n, total_h = total_n + len(executable), total_h + len(executable) - len(missed)
            shown = ", ".join(str(n) for n in missed[:12]) + (" ..." if len(missed) > 12 else "")
            print(f"  {path:<60} {len(executable) - len(missed):>4}/{len(executable):<4} executed" + (f"; not executed: {shown}" if missed else ""))
        print(f"  Total: {total_h} of {total_n} changed executable lines executed ({percent(total_h, total_n):.1f}%)")


if __name__ == "__main__":
    sys.exit(main())

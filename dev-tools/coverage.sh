#!/bin/bash
#
# Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
# or more contributor license agreements. Licensed under the Elastic License
# 2.0 and the following additional limitation. Functionality enabled by the
# files subject to the Elastic License 2.0 may only be used in production when
# invoked by an Elasticsearch process with a license key installed that permits
# use of machine learning features. You may not use this file except in
# compliance with the Elastic License 2.0 and the foregoing additional
# limitation.
#
# Builds ml-cpp with gcov instrumentation, runs the unit tests and writes
# coverage reports. Linux and GCC only.
#
# Run it in the Linux build image (docker.elastic.co/ml-dev/ml-linux-build:<N>)
# with the source mounted, for example:
#
#   docker run --rm --privileged -v $PWD:/ml-cpp -w /ml-cpp docker.elastic.co/ml-dev/ml-linux-build:35 \
#     bash dev-tools/coverage.sh -o /ml-cpp/coverage-report
#
# --privileged lets the sandbox tests create user namespaces; without it they fail
# (and still contribute the coverage they reach).
#
# gcovr is needed to write the reports (python3 -m pip install gcovr; it needs
# Python 3.9 or later, which the build image does not have by default).
#
# Usage: dev-tools/coverage.sh [-o DIR] [-b DIR] [-j N] [-t SECS] [-p N] [-x FILE] [-d GIT_REF] [-O LEVEL] [-u MODE] [-r]
#   -o DIR      where to write the reports (default coverage-report)
#   -b DIR      build directory (default cmake-build-coverage)
#   -j N        jobs for the build (default the number of CPUs)
#   -t SECS     time limit for each test case (default 1800). A killed test
#               writes no coverage data, so give slow tests enough time.
#   -p N        test cases to run at once (default 4)
#   -x FILE     skip test cases matching a regular expression on a line of FILE (default
#               dev-tools/coverage_exclude.txt; -x none skips nothing)
#   -d GIT_REF  also report coverage of the lines changed since GIT_REF
#   -O LEVEL    compile with -O<LEVEL> (default 1). -O 0 is the most precise but about
#               40 times slower for the unit tests: with -O 1 about 3% of the lines
#               the unit tests execute are reported as not executed, mostly lines such
#               as "return 0;", "break;" and case labels which the compiler merges.
#   -u MODE     how gcov counters are updated: single (default) or atomic (slower)
#   -r          reuse the existing build and coverage data; only write reports
#
# Each test case runs in its own process. gcov adds each process's counts to
# the .gcda files, so a test case which aborts only loses its own coverage.
# Failing test cases are listed in failures.txt in the output directory; the
# script succeeds if it wrote the reports.

set -u

SRC_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUT_DIR=coverage-report
BUILD_DIR=cmake-build-coverage
BUILD_JOBS=$(nproc)
TEST_TIMEOUT=1800
TEST_JOBS=4
EXCLUDE_FILE=$SRC_DIR/dev-tools/coverage_exclude.txt
DIFF_BASE=
REUSE=false
OPT_LEVEL=1
UPDATE_MODE=

while getopts "o:b:j:t:p:x:d:O:u:rh" option; do
    case "$option" in
        o) OUT_DIR=$OPTARG ;;
        b) BUILD_DIR=$OPTARG ;;
        j) BUILD_JOBS=$OPTARG ;;
        t) TEST_TIMEOUT=$OPTARG ;;
        p) TEST_JOBS=$OPTARG ;;
        x) EXCLUDE_FILE=$OPTARG ;;
        d) DIFF_BASE=$OPTARG ;;
        O) OPT_LEVEL=$OPTARG ;;
        u) UPDATE_MODE=$OPTARG ;;
        r) REUSE=true ;;
        *) sed -n '/^# Usage/,/^# script succeeds/p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
    esac
done

cd "$SRC_DIR" || exit 1
# set_env.sh refers to variables it has not set.
if [ -f set_env.sh ]; then set +u; . ./set_env.sh; set -u; fi
mkdir -p "$OUT_DIR"; OUT_DIR=$(cd "$OUT_DIR" && pwd)
case "$BUILD_DIR" in /*) ;; *) BUILD_DIR=$SRC_DIR/$BUILD_DIR ;; esac

GCOVR=
for candidate in "gcovr" "python3 -m gcovr" "python3.9 -m gcovr" "python3.11 -m gcovr"; do
    if $candidate --version >/dev/null 2>&1; then GCOVR=$candidate; break; fi
done
if [ -z "$GCOVR" ]; then
    echo "gcovr is not installed. Install it with: python3 -m pip install gcovr (Python 3.9 or later)." >&2
    exit 2
fi
GCOV=${GCOV:-$(dirname "$(command -v "${CXX:-g++}")")/gcov}
[ -x "$GCOV" ] || GCOV=gcov

: > "$OUT_DIR/timings.txt"
elapsed() { echo "$1: $(( $(date +%s) - $2 )) s" | tee -a "$OUT_DIR/timings.txt"; }

if [ "$REUSE" = false ]; then
    start=$(date +%s)
    # Stale counters from an earlier run would be added to this one.
    find "$BUILD_DIR" -name '*.gcda' -delete 2>/dev/null
    TOOLCHAIN=
    [ -f "cmake/linux-$(uname -m).cmake" ] && TOOLCHAIN="-DCMAKE_TOOLCHAIN_FILE=cmake/linux-$(uname -m).cmake"
    # Debug with ML_COVERAGE set adds --coverage (see cmake/variables.cmake). Unity builds blur per-file numbers.
    [ -n "$UPDATE_MODE" ] && export ML_COVERAGE_UPDATE=$UPDATE_MODE
    ML_DEBUG=1 ML_COVERAGE=1 cmake -B "$BUILD_DIR" -S "$SRC_DIR" $TOOLCHAIN \
        -DCMAKE_BUILD_TYPE=Debug -DCMAKE_UNITY_BUILD=OFF -DML_PCH=OFF \
        ${OPT_LEVEL:+-DCMAKE_CXX_FLAGS=-O$OPT_LEVEL} || exit 1
    ML_DEBUG=1 ML_COVERAGE=1 cmake --build "$BUILD_DIR" -j "$BUILD_JOBS" -t build_tests || exit 1
    elapsed "build" "$start"

    start=$(date +%s)
    : > "$OUT_DIR/cases.txt"
    while read -r binary; do
        dir=$(dirname "$binary"); relative=${dir#"$BUILD_DIR"/test/}
        # Each test binary runs in its unit test source directory, which holds its testfiles.
        "$binary" --list_content 2>&1 | awk -v b="$binary" -v d="$SRC_DIR/$relative" \
            '/^[A-Za-z]/{s=$1; sub(/\*$/,"",s)} /^    /{t=$1; sub(/\*$/,"",t); print b "|" d "|" s "/" t}' >> "$OUT_DIR/cases.txt"
    done < <(find "$BUILD_DIR/test" -name 'ml_test_*' -type f -perm -u+x | sort)
    if [ "$EXCLUDE_FILE" != none ] && [ -f "$EXCLUDE_FILE" ]; then
        grep -v -E '^[[:space:]]*(#|$)' "$EXCLUDE_FILE" > "$OUT_DIR/exclude.regex"
        grep -v -E -f "$OUT_DIR/exclude.regex" "$OUT_DIR/cases.txt" > "$OUT_DIR/cases.run" || true
    else
        cp "$OUT_DIR/cases.txt" "$OUT_DIR/cases.run"
    fi
    echo "Running $(wc -l < "$OUT_DIR/cases.run") of $(wc -l < "$OUT_DIR/cases.txt") test cases"
    export TEST_TIMEOUT
    run_case() {
        IFS='|' read -r binary dir name <<< "$1"
        cd "$dir" && timeout "$TEST_TIMEOUT" "$binary" --run_test="$name" > /dev/null 2>&1
        rc=$?
        [ $rc -ne 0 ] && echo "rc=$rc ${dir#*/}/$name"
        return 0
    }
    export -f run_case
    xargs -P "$TEST_JOBS" -I{} bash -c 'run_case "$1"' _ {} < "$OUT_DIR/cases.run" > "$OUT_DIR/failures.txt" 2>/dev/null
    echo "$(wc -l < "$OUT_DIR/failures.txt") test cases failed or timed out (rc=124 is a time out); see failures.txt"
    elapsed "tests" "$start"
fi

start=$(date +%s)
# CMake's compiler checks leave coverage notes with no source, which gcovr cannot resolve.
find "$BUILD_DIR/CMakeFiles" -maxdepth 3 \( -name '*.gcno' -o -name '*.gcda' \) -delete 2>/dev/null
# --merge-mode-functions copes with inline functions whose line numbers differ between translation units.
# A single job avoids gcov processes writing the same header's output file.
# Hot inline functions can legitimately have counts above gcovr's suspicious-hits threshold, and
# non-atomic counters can leave derived counts negative.
$GCOVR -r "$SRC_DIR" --object-directory "$BUILD_DIR" --gcov-executable "$GCOV" \
    --filter "$SRC_DIR/lib/" --filter "$SRC_DIR/include/" --filter "$SRC_DIR/bin/" \
    --exclude '.*/unittest/.*' --exclude '.*/3rd_party/.*' \
    --merge-mode-functions merge-use-line-0 -j 1 \
    --gcov-ignore-parse-errors suspicious_hits.warn_once_per_file \
    --gcov-ignore-parse-errors negative_hits.warn_once_per_file \
    --json "$OUT_DIR/coverage.json" --html-details "$OUT_DIR/index.html" > "$OUT_DIR/gcovr.log" 2>&1 \
    || { echo "gcovr failed; see $OUT_DIR/gcovr.log" >&2; tail -8 "$OUT_DIR/gcovr.log" >&2; exit 1; }
elapsed "report" "$start"

SUMMARY_ARGS=("$OUT_DIR/coverage.json")
[ -n "$DIFF_BASE" ] && SUMMARY_ARGS+=(--base "$DIFF_BASE")
python3 "$SRC_DIR/dev-tools/coverage_summary.py" "${SUMMARY_ARGS[@]}" | tee "$OUT_DIR/summary.txt"
echo "Reports written to $OUT_DIR (index.html, coverage.json, summary.txt, timings.txt, failures.txt)"

#!/bin/bash
# Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
# or more contributor license agreements. Licensed under the Elastic License
# 2.0 and the following additional limitation. Functionality enabled by the
# files subject to the Elastic License 2.0 may only be used in production when
# invoked by an Elasticsearch process with a license key installed that permits
# use of machine learning features. You may not use this file except in
# compliance with the Elastic License 2.0 and the foregoing additional
# limitation.

# Test step: downloads the test bundle from the build step, extracts it, and
# runs all test suites in parallel via CTest.
#
# The test bundle contains pre-built test executables and ALL shared libraries.
# We set DYLD_LIBRARY_PATH (macOS) / LD_LIBRARY_PATH (Linux) to override the
# absolute rpaths baked in at link time, allowing the executables to find libs
# even though this agent's workspace path differs from the build agent's.

set -eo pipefail

HARDWARE_ARCH=$(uname -m | sed 's/arm64/aarch64/')
OS=$(uname -s | tr "A-Z" "a-z")
TEST_BUNDLE="${OS}-${HARDWARE_ARCH}-test-bundle.tar.gz"

# set_env.sh replaces PATH on Linux, which drops the agent's directory, so
# remember where the agent is for the upload at the end.
BUILDKITE_AGENT_BIN="$(command -v buildkite-agent || true)"

if [[ "$(uname)" = "Linux" ]]; then
    BUILD_DIR="cmake-build-docker"
elif [[ "${ML_DEBUG:-0}" != "0" ]]; then
    BUILD_DIR="cmake-build-debug"
else
    BUILD_DIR="cmake-build-relwithdebinfo"
fi

cd "${REPO_ROOT:-.}"

# Slowest passing batch seen is ~150s, so fail a hung one in 15 minutes rather
# than 45.  Debug builds are slower and keep the default.
if [[ "${ML_DEBUG:-0}" == "0" ]]; then
    export TEST_TIMEOUT="${TEST_TIMEOUT:-900}"
fi

echo "--- Downloading test bundle"
if [ -n "${BUILD_STEP_KEY:-}" ]; then
    buildkite-agent artifact download "${TEST_BUNDLE}" . --step "${BUILD_STEP_KEY}"
else
    buildkite-agent artifact download "${TEST_BUNDLE}" .
fi

echo "--- Extracting test bundle"
tar xzf "${TEST_BUNDLE}"
BUNDLE_MB=$(du -m "${TEST_BUNDLE}" | cut -f1)
echo "Extracted ${TEST_BUNDLE} (${BUNDLE_MB}MB)"
rm -f "${TEST_BUNDLE}"

TEST_OUTCOME=0

if [[ "$HARDWARE_ARCH" = aarch64 && -z "${CPP_CROSS_COMPILE:-}" && "$(uname)" = Linux ]]; then
    # --- Linux aarch64: run tests inside Docker container from base image ---
    # aarch64 Buildkite k8s pods are the only runners here with userns
    # capability (mount("proc", ...) succeeds), so this is the only branch
    # that can exercise ML_SANDBOX2_REQUIRE=enforced - and it runs only that
    # mode: aarch64 is pinned to enforced, x86_64 stays fail-closed. A
    # second fail_closed pass on this same host/kernel would assert the
    # absence of the very userns capability the enforced pass just proved
    # present, so exactly one of the two could ever pass.
    export ML_SANDBOX2_REQUIRE=enforced

    BASE_IMAGE="docker.elastic.co/ml-dev/ml-linux-aarch64-native-build:18"

. ./dev-tools/docker/prefetch_docker_image.sh
    prefetch_docker_image "$BASE_IMAGE"

    echo "--- Running tests (Docker, ML_SANDBOX2_REQUIRE=${ML_SANDBOX2_REQUIRE})"
    docker run --rm \
        -v "$(pwd)/${BUILD_DIR}:/ml-cpp/${BUILD_DIR}" \
        -v "$(pwd)/build:/ml-cpp/build" \
        -v "$(pwd)/lib:/ml-cpp/lib" \
        -v "$(pwd)/bin:/ml-cpp/bin" \
        -v "$(pwd)/cmake:/ml-cpp/cmake:ro" \
        -v "$(pwd)/set_env.sh:/ml-cpp/set_env.sh:ro" \
        -v "$(pwd)/gradle.properties:/ml-cpp/gradle.properties:ro" \
        -e BOOST_TEST_OUTPUT_FORMAT_FLAGS="${BOOST_TEST_OUTPUT_FORMAT_FLAGS:-}" \
        -e ML_SANDBOX2_REQUIRE="${ML_SANDBOX2_REQUIRE}" \
        ${TEST_TIMEOUT:+-e TEST_TIMEOUT="${TEST_TIMEOUT}"} \
        -w /ml-cpp \
        $BASE_IMAGE bash -c '
            source ./set_env.sh

            LIB_DIRS=$(find /ml-cpp/cmake-build-docker/lib /ml-cpp/build/distribution \
                -name "*.so" -exec dirname {} \; 2>/dev/null | sort -u | tr "\n" ":")
            export LD_LIBRARY_PATH="${LIB_DIRS}/usr/local/gcc133/lib64:/usr/local/gcc133/lib"

            chmod -R +x cmake-build-docker/test/ 2>/dev/null

            cmake \
                -DSOURCE_DIR=/ml-cpp \
                -DBUILD_DIR=/ml-cpp/cmake-build-docker \
                -P cmake/run-all-tests-parallel.cmake
        ' || TEST_OUTCOME=$?

    # Seccomp tests run inside the Docker container which shares the host
    # kernel, so the kernel's seccomp filters are exercised without needing
    # a separate outside-Docker run.

else
    # --- Linux x86_64 / macOS: run tests directly ---
    # x86_64 Buildkite k8s pods get EPERM on mount("proc", ...) - there is no
    # userns-capable x86_64 CI runner today, so this is an accepted gap in
    # enforced-mode coverage on that architecture. Only fail_closed runs
    # here; do not add an enforced pass to this branch. This
    # also covers aarch64 cross-compile builds, which fall through to this
    # same branch via the "-z ${CPP_CROSS_COMPILE:-}" condition above, so
    # they get fail_closed coverage too rather than being skipped entirely.
    export ML_SANDBOX2_REQUIRE=fail_closed

    . ./set_env.sh

    find ${BUILD_DIR}/test -name "ml_test_*" -type f -exec chmod +x {} \;

    LIB_DIRS=$(find "$(pwd)/${BUILD_DIR}/lib" "$(pwd)/build/distribution" \
        \( -name "*.so" -o -name "*.dylib" \) -not -path "*.dSYM*" \
        -exec dirname {} \; 2>/dev/null | sort -u | tr '\n' ':')

    if [[ "$(uname)" = "Linux" ]]; then
        export LD_LIBRARY_PATH="${LIB_DIRS}/usr/local/gcc133/lib64:/usr/local/gcc133/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    else
        export DYLD_LIBRARY_PATH="${LIB_DIRS}${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
    fi

    echo "--- Running tests (ML_SANDBOX2_REQUIRE=${ML_SANDBOX2_REQUIRE})"
    cmake \
        -DSOURCE_DIR="$(pwd)" \
        -DBUILD_DIR="$(pwd)/${BUILD_DIR}" \
        -P cmake/run-all-tests-parallel.cmake || TEST_OUTCOME=$?
fi

# Upload test results
echo "--- Uploading test results"
TEST_RESULTS_ARCHIVE=${OS}-${HARDWARE_ARCH}-unit_test_results.tgz
find . \( -path "*/**/ml_test_*.out" -o -path "*/**/*.junit" \) -print0 | tar czf ${TEST_RESULTS_ARCHIVE} --null -T - 2>/dev/null || true
if [ -f "${TEST_RESULTS_ARCHIVE}" ]; then
    ARCHIVE_MB=$(du -m "${TEST_RESULTS_ARCHIVE}" | cut -f1)
    echo "Uploading ${TEST_RESULTS_ARCHIVE} (${ARCHIVE_MB}MB)"
    # Show the agent's error rather than hiding it.
    "${BUILDKITE_AGENT_BIN:-buildkite-agent}" artifact upload "${TEST_RESULTS_ARCHIVE}" || echo "WARNING: failed to upload ${TEST_RESULTS_ARCHIVE}"
else
    echo "No test results archive created"
fi

exit $TEST_OUTCOME

#!/bin/bash
# THROWAWAY DIAGNOSTIC: print what a Buildkite job's sandbox looks like.
# Read-only, and never prints the environment (which holds secrets).
# Not for merging.

echo "=== AGENT DIAG BEGIN job=${BUILDKITE_LABEL:-?} ==="
echo "date: $(date -u +%FT%TZ)  host: $(hostname)  agent: ${BUILDKITE_AGENT_NAME:-?}"
echo "uname: $(uname -a)"
echo "/proc/version: $(cat /proc/version 2>&1 | cut -c1-200)"
echo "os-release: $(. /etc/os-release 2>/dev/null; echo "${PRETTY_NAME:-?}")"
echo "--- seccomp / privileges (/proc/self/status)"
grep -E '^(Seccomp|Seccomp_filters|NoNewPrivs|CapEff|CapBnd|Uid|Gid):' /proc/self/status 2>&1
echo "--- ia32 / vsyscall hints"
ls /proc/sys/abi 2>&1 | tr '\n' ' '; echo
echo "kernel.osrelease: $(cat /proc/sys/kernel/osrelease 2>&1)"
echo "vm product: $(cat /sys/class/dmi/id/product_name 2>&1 | head -1)"
echo "--- container hints"
echo "pid1: $(tr '\0' ' ' </proc/1/cmdline 2>&1 | cut -c1-120)"
head -4 /proc/self/cgroup 2>&1 | cut -c1-160
grep -m3 -E ' / (rootfs|overlay|9p|virtiofs|gofer)' /proc/self/mountinfo 2>&1 | cut -c1-200
echo "KUBERNETES_SERVICE_HOST set: $([ -n "${KUBERNETES_SERVICE_HOST:-}" ] && echo yes || echo no)"
echo "dmesg: $(dmesg 2>&1 | head -2 | tr '\n' '|' | cut -c1-200)"
echo "--- int \$0x80 probe in a child (what CSystemCallFilterTest does)"
if command -v gcc >/dev/null 2>&1 && [ "$(uname -m)" = x86_64 ]; then
  T=$(mktemp -d)
  cat > "$T/p.c" <<'C'
#include <stdio.h>
#include <stdlib.h>
#include <signal.h>
#include <string.h>
#include <unistd.h>
#include <sys/prctl.h>
#include <sys/wait.h>
int main(void) {
    printf("prctl(PR_GET_SECCOMP)=%d\n", prctl(PR_GET_SECCOMP));
    fflush(stdout);
    pid_t c = fork();
    if (c == 0) {
        long r;
        __asm__ volatile("int $0x80" : "=a"(r) : "a"(24L), "b"(0), "c"(0), "d"(0), "S"(0), "D"(0) : "memory", "cc");
        _exit(r >= 0 ? 0 : 1);
    }
    int st = 0;
    waitpid(c, &st, 0);
    if (WIFSIGNALED(st)) printf("child killed by signal %d (%s)%s\n", WTERMSIG(st), strsignal(WTERMSIG(st)), WCOREDUMP(st) ? " core" : "");
    else printf("child exited with status %d (0 = i386 getuid worked, 1 = returned an error such as -ENOSYS)\n", WEXITSTATUS(st));
    return 0;
}
C
  gcc -O0 -o "$T/p" "$T/p.c" 2>&1 | head -3 && "$T/p" 2>&1
  rm -rf "$T"
else
  echo "no gcc or not x86_64: probe skipped"
fi
echo "=== AGENT DIAG END ==="

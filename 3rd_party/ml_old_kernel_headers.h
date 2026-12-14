/*
 * Copyright Elasticsearch B.V. and/or licensed to Elasticsearch B.V. under one
 * or more contributor license agreements. Licensed under the Elastic License
 * 2.0 and the following additional limitation. Functionality enabled by the
 * files subject to the Elastic License 2.0 may only be used in production when
 * invoked by an Elasticsearch process with a license key installed that permits
 * use of machine learning features. You may not use this file except in
 * compliance with the Elastic License 2.0 and the foregoing additional
 * limitation.
 */

/*
 * Force-included (-include) when compiling the vendored sandboxed-api sources.
 *
 * The CentOS 7 build images ship kernel headers older than Linux 3.19
 * (__NR_execveat), 3.5 (PTRACE_EVENT_SECCOMP) PTRACE_O_EXITKILL, PTRACE_EVENT_STOP and the ARM/AArch64 audit constants, which sandbox2 references
 * unconditionally. The kernels the sandbox runs on support both, so supply
 * the constants when the headers lack them.
 */
#ifndef ML_OLD_KERNEL_HEADERS_H
#define ML_OLD_KERNEL_HEADERS_H

#include <elf.h>
#include <linux/audit.h>
#include <sys/ptrace.h>
#include <sys/syscall.h>

#ifndef PTRACE_EVENT_SECCOMP
#define PTRACE_EVENT_SECCOMP 7
#endif

#ifndef __NR_execveat
#if defined(__x86_64__)
#define __NR_execveat 322
#elif defined(__aarch64__)
#define __NR_execveat 281
#endif
#endif

#ifndef PTRACE_O_EXITKILL
#define PTRACE_O_EXITKILL (1 << 20)
#endif

#ifndef PTRACE_EVENT_STOP
#define PTRACE_EVENT_STOP 128
#endif

#ifndef EM_ARM
#define EM_ARM 40
#endif

#ifndef EM_AARCH64
#define EM_AARCH64 183
#endif

#ifndef AUDIT_ARCH_AARCH64
#define AUDIT_ARCH_AARCH64 (EM_AARCH64 | __AUDIT_ARCH_64BIT | __AUDIT_ARCH_LE)
#endif

#endif // ML_OLD_KERNEL_HEADERS_H

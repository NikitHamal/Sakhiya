/* Copyright (C) 2026 Nikit Hamal. SPDX-License-Identifier: GPL-2.0-or-later */
#include "team.h"

#include <stdint.h>
#include <string.h>

#ifdef _WIN32
#include <process.h>
#include <windows.h>
typedef HANDLE thread_t;
typedef HANDLE sem;
#define SEM_INIT(s) ((s) = CreateSemaphoreW(NULL, 0, 64, NULL))
#define SEM_POST(s) ReleaseSemaphore(s, 1, NULL)
#define SEM_WAIT(s) WaitForSingleObject(s, INFINITE)
#define SEM_FREE(s) CloseHandle(s)
#define YIELD() SwitchToThread()
static int cores(void) {
	SYSTEM_INFO i;
	GetSystemInfo(&i);
	return (int)i.dwNumberOfProcessors;
}
#else
#include <pthread.h>
#include <sched.h>
#include <semaphore.h>
#include <unistd.h>
typedef pthread_t thread_t;
typedef sem_t sem;
#define SEM_INIT(s) sem_init(&(s), 0, 0)
#define SEM_POST(s) sem_post(&(s))
#define SEM_WAIT(s) \
	while (sem_wait(&(s))) {}
#define SEM_FREE(s) sem_destroy(&(s))
#define YIELD() sched_yield()
static int cores(void) { return (int)sysconf(_SC_NPROCESSORS_ONLN); }
#endif

struct sk_team {
	int members, arrived, round; /* barrier */
	sk_job job;
	void *arg;
};

static struct {
	int lock, busy, users, threads, quit, limit, sem_ready;
	thread_t t[SK_MAX_TEAM];
	sem wake[SK_MAX_TEAM];
	sk_team team;
} g;

static void lock(void) {
	while (__atomic_exchange_n(&g.lock, 1, __ATOMIC_ACQUIRE)) YIELD();
}

static void unlock(void) { __atomic_store_n(&g.lock, 0, __ATOMIC_RELEASE); }

void sk_team_meet(sk_team *t) {
	int members = t->members; /* read before arriving: once all have, the next job may change it */
	if (members < 2) return;
	int round = __atomic_load_n(&t->round, __ATOMIC_ACQUIRE);
	if (__atomic_add_fetch(&t->arrived, 1, __ATOMIC_ACQ_REL) == members) {
		__atomic_store_n(&t->arrived, 0, __ATOMIC_RELAXED);
		__atomic_store_n(&t->round, round + 1, __ATOMIC_RELEASE);
		return;
	}
	/* the others are microseconds away; give the processor up if they are not */
	for (int i = 0; __atomic_load_n(&t->round, __ATOMIC_ACQUIRE) == round; i++) {
		if (i < 2000) __builtin_ia32_pause();
		else YIELD();
	}
}

#ifdef _WIN32
static unsigned __stdcall
#else
static void *
#endif
worker(void *p) {
	int me = (int)(intptr_t)p;
	for (;;) {
		SEM_WAIT(g.wake[me]);
		if (__atomic_load_n(&g.quit, __ATOMIC_ACQUIRE)) break;
		g.team.job(g.team.arg, &g.team, me, g.team.members);
		sk_team_meet(&g.team);
	}
	return 0;
}

static int start_thread(int i) {
#ifdef _WIN32
	/* worker is stdcall, which the 32-bit build needs */
	g.t[i] = (HANDLE)_beginthreadex(NULL, 0, worker, (void *)(intptr_t)i, 0, NULL);
	if (!g.t[i]) return 0;
	SetThreadPriority(g.t[i], THREAD_PRIORITY_ABOVE_NORMAL);
	return 1;
#else
	return pthread_create(&g.t[i], NULL, worker, (void *)(intptr_t)i) == 0;
#endif
}

void sk_team_open(void) {
	lock();
	g.users++;
	unlock();
}

void sk_team_close(void) {
	lock();
	if (--g.users == 0) {
		__atomic_store_n(&g.quit, 1, __ATOMIC_RELEASE);
		for (int i = 1; i <= g.threads; i++) SEM_POST(g.wake[i]);
		for (int i = 1; i <= g.threads; i++) {
#ifdef _WIN32
			WaitForSingleObject(g.t[i], INFINITE);
			CloseHandle(g.t[i]);
#else
			pthread_join(g.t[i], NULL);
#endif
		}
		for (int i = 1; i <= g.sem_ready; i++) SEM_FREE(g.wake[i]);
		g.threads = g.sem_ready = g.quit = 0;
	}
	unlock();
}

void sk_team_limit(int members) { g.limit = members; }

void sk_team_run(sk_job job, void *arg, int members) {
	static int n;
	if (!n) n = cores();
	int most = g.limit > 0 ? g.limit : n > 2 ? n - 1 : n; /* leave a core for the program being read */
	if (most > SK_MAX_TEAM) most = SK_MAX_TEAM;
	if (members > most) members = most;
	int mine = 0;
	if (members > 1) {
		lock();
		if (!g.busy) {
			mine = g.busy = 1;
			while (g.threads < members - 1) {
				int i = g.threads + 1;
				if (g.sem_ready < i) {
					SEM_INIT(g.wake[i]);
					g.sem_ready = i;
				}
				if (!start_thread(i)) break;
				g.threads = i;
			}
			if (members > g.threads + 1) members = g.threads + 1;
		}
		unlock();
	}
	if (!mine || members < 2) {
		sk_team alone = {1, 0, 0, job, arg};
		job(arg, &alone, 0, 1);
	} else {
		g.team.members = members;
		g.team.job = job;
		g.team.arg = arg;
		g.team.arrived = 0;
		for (int i = 1; i < members; i++) SEM_POST(g.wake[i]);
		job(arg, &g.team, 0, members);
		sk_team_meet(&g.team);
	}
	if (mine) {
		lock();
		g.busy = 0;
		unlock();
	}
}

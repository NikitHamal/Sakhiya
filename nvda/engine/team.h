/* Copyright (C) 2026 Nikit Hamal. SPDX-License-Identifier: GPL-2.0-or-later */
/* A small team of threads that run one function together and meet at barriers. */
#ifndef SK_TEAM_H
#define SK_TEAM_H

#define SK_MAX_TEAM 4

typedef struct sk_team sk_team;
typedef void (*sk_job)(void *arg, sk_team *t, int me, int members);

void sk_team_open(void);  /* called when a voice is loaded */
void sk_team_close(void); /* the last call ends the threads, so the library can be unloaded */
void sk_team_limit(int members);
/* runs job(arg, team, 0..members-1, members) and returns when all are done; runs alone if the team is busy or one is enough */
void sk_team_run(sk_job job, void *arg, int members);
void sk_team_meet(sk_team *t);

#endif

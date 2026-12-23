/* Loads the Windows DLL the way NVDA does and writes what it says: windows.exe dll voice out.raw */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <windows.h>

#include "../engine/sakhiya.h"

int main(int argc, char **argv) {
	static uint8_t data[8000000];
	FILE *f = argc > 3 ? fopen(argv[2], "rb") : NULL;
	if (!f) return 2;
	size_t n = fread(data, 1, sizeof data, f);
	fclose(f);
	HMODULE m = LoadLibraryA(argv[1]);
	if (!m) return printf("LoadLibrary failed %lu\n", GetLastError()), 3;
#define F(name) __typeof__(name) *p_##name = (void *)GetProcAddress(m, #name)
	F(sk_load);
	F(sk_start);
	F(sk_read);
	F(sk_free);
	F(sk_cpu);
	F(sk_force_cpu);
	int32_t ids[60], st[60];
	for (int i = 0; i < 60; i++) ids[i] = i % 5 == 4 ? 1 : 9 + (i * 7) % 50, st[i] = i % 3;
	f = fopen(argv[3], "wb");
	for (int pass = 0; pass < 2; pass++) {
		if (pass) p_sk_force_cpu("sse2");
		sk_voice *v = p_sk_load(data, n);
		if (!v) return 4;
		sk_params p = {.speed = 1, .pitch = 1, .expression = 1, .gain = 1, .pause = 1, .max_lead = 2, .max_trail = 3, .seed = 42, .raw = 1};
		LARGE_INTEGER a, b, c, q;
		QueryPerformanceFrequency(&q);
		int16_t buf[1024];
		double first = 0, all = 0;
		for (int r = 0; r < 4; r++) {
			QueryPerformanceCounter(&a);
			p_sk_start(v, ids, st, 60, &p, NULL);
			int k = p_sk_read(v, buf, 480);
			QueryPerformanceCounter(&b);
			while (k > 0) {
				if (r == 0) fwrite(buf, 2, k, f);
				k = p_sk_read(v, buf, 1024);
			}
			QueryPerformanceCounter(&c);
			first = 1e3 * (b.QuadPart - a.QuadPart) / q.QuadPart, all = 1e3 * (c.QuadPart - a.QuadPart) / q.QuadPart;
		}
		printf("%d-bit %s: first sound %.1f ms, all %.1f ms\n", (int)sizeof(void *) * 8, p_sk_cpu(), first, all);
		p_sk_free(v);
	}
	fclose(f);
	FreeLibrary(m);
	Sleep(50);
	return 0;
}

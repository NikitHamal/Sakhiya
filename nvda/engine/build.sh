#!/bin/sh
# Builds the engine: ./build.sh linux | win64 | win32   (the Windows ones need mingw-w64)
set -e
cd "$(dirname "$0")"
target=${1:-linux}
out=../addon/synthDrivers/sakhiya
flags="-std=gnu11 -O3 -ffast-math -fno-finite-math-only -fvisibility=hidden -Wall -Wextra -Wno-psabi"
link="-shared -s"
case $target in
	linux) cc=${CC:-gcc}; lib=../build/libsakhiya.so; flags="$flags -fPIC"; link="$link -lm -lpthread" ;;
	win64) cc=x86_64-w64-mingw32-gcc; lib=$out/sakhiya64.dll; link="$link -static" ;;
	# 32-bit callers only promise a 4-byte aligned stack
	win32) cc=i686-w64-mingw32-gcc; lib=$out/sakhiya32.dll; flags="$flags -msse2 -mfpmath=sse -mstackrealign"; link="$link -static" ;;
	*) echo "linux, win64 or win32" >&2; exit 1 ;;
esac
obj=../build/$target
mkdir -p "$obj" "$(dirname "$lib")"
# GCC does not keep 32-byte stack slots aligned on Windows, so ask the assembler for unaligned moves
[ "$target" = linux ] || avx="-Wa,-muse-unaligned-vector-move"
$cc $flags -c kernels.c -o "$obj/kernels_sse2.o"
$cc $flags -DSK_AVX2 -mavx2 -mfma $avx -c kernels.c -o "$obj/kernels_avx2.o"
$cc $flags -c sakhiya.c -o "$obj/sakhiya.o"
$cc $flags -c team.c -o "$obj/team.o"
$cc $flags -c vocoder.c -o "$obj/vocoder.o"
$cc "$obj"/*.o $link -o "$lib"
echo "$lib $(wc -c < "$lib") bytes"

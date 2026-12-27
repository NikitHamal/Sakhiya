#!/bin/sh
# Builds the engine: ./build.sh linux | win64 | win32   (the Windows ones need mingw-w64)
# Engine selection: SAKHIYA_ENGINE=cpp (default, shared C++17 GGUF v3 engine) or SAKHIYA_ENGINE=c (legacy C11 .skv engine)
set -e
cd "$(dirname "$0")"
target=${1:-linux}
engine=${SAKHIYA_ENGINE:-cpp}
out=../addon/synthDrivers/sakhiya
obj=../build/$target
rm -rf "$obj"
mkdir -p "$obj" "$out" ../build

if [ "$engine" = c ]; then
	flags="-std=gnu11 -O3 -ffast-math -fno-finite-math-only -fvisibility=hidden -Wall -Wextra -Wno-psabi"
	link="-shared -s"
	case $target in
		linux) cc=${CC:-gcc}; lib=../build/libsakhiya.so; flags="$flags -fPIC"; link="$link -lm -lpthread" ;;
		win64) cc=x86_64-w64-mingw32-gcc; lib=$out/sakhiya64.dll; link="$link -static" ;;
		# 32-bit callers only promise a 4-byte aligned stack
		win32) cc=i686-w64-mingw32-gcc; lib=$out/sakhiya32.dll; flags="$flags -msse2 -mfpmath=sse -mstackrealign"; link="$link -static" ;;
		*) echo "linux, win64 or win32" >&2; exit 1 ;;
	esac
	# GCC does not keep 32-byte stack slots aligned on Windows, so ask the assembler for unaligned moves
	[ "$target" = linux ] || avx="-Wa,-muse-unaligned-vector-move"
	$cc $flags -c kernels.c -o "$obj/kernels_sse2.o"
	$cc $flags -DSK_AVX2 -mavx2 -mfma $avx -c kernels.c -o "$obj/kernels_avx2.o"
	$cc $flags -c sakhiya.c -o "$obj/sakhiya.o"
	$cc $flags -c team.c -o "$obj/team.o"
	$cc $flags -c vocoder.c -o "$obj/vocoder.o"
	$cc "$obj"/*.o $link -o "$lib"
	echo "$lib $(wc -c < "$lib") bytes"
	exit 0
fi

if [ "$engine" != cpp ]; then
	echo "SAKHIYA_ENGINE must be 'cpp' or 'c' (got '$engine')" >&2
	exit 1
fi

flags="-std=c++17 -O3 -fno-exceptions -fno-rtti -fvisibility=hidden -fvisibility-inlines-hidden -Wall -Wextra -Wno-psabi -Wno-unknown-pragmas"
link="-shared -s"
case $target in
	linux)
		cxx=${CXX:-g++}
		lib=../build/libsakhiya.so
		flags="$flags -fPIC"
		link="$link -lm -lpthread"
		;;
	win64)
		cxx=$(command -v x86_64-w64-mingw32-g++-posix || echo x86_64-w64-mingw32-g++)
		lib=$out/sakhiya64.dll
		link="$link -static -static-libgcc -static-libstdc++"
		;;
	win32)
		# 32-bit callers only promise a 4-byte aligned stack
		cxx=$(command -v i686-w64-mingw32-g++-posix || echo i686-w64-mingw32-g++)
		lib=$out/sakhiya32.dll
		flags="$flags -msse2 -mfpmath=sse -mstackrealign"
		link="$link -static -static-libgcc -static-libstdc++"
		;;
	*) echo "linux, win64 or win32" >&2; exit 1 ;;
esac

# GCC does not keep 32-byte stack slots aligned on Windows, so ask the assembler for unaligned moves
[ "$target" = linux ] || avx="-Wa,-muse-unaligned-vector-move"
$cxx $flags -DSK_BACKEND_SSE2 -DSAKHIYA_LAYA_NS=sakhiya_laya_sse2 -msse2 -c sakhiya_cpp.cpp -o "$obj/sakhiya_sse2.o"
$cxx $flags -DSK_BACKEND_AVX2 -DSAKHIYA_LAYA_NS=sakhiya_laya_avx2 -mavx2 -mfma $avx -c sakhiya_cpp.cpp -o "$obj/sakhiya_avx2.o"
$cxx $flags -DSK_ABI_DISPATCH -msse2 -c sakhiya_cpp.cpp -o "$obj/sakhiya_dispatch.o"
$cxx "$obj"/*.o $link -o "$lib"
echo "$lib $(wc -c < "$lib") bytes"

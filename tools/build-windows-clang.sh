#!/usr/bin/env bash
# Cross-builds the Windows x64 plugins on Linux with clang + MinGW-w64 (no MSVC needed):
#   BM3DCPU_AVS.dll, BM3DCUDA_AVS.dll (clang CUDA), BM3DCUDA_RTC_AVS.dll
# and collects them with the NVIDIA runtime DLLs they need into dist/x64.
#
# Needs (Ubuntu 24.04): clang lld llvm mingw-w64 cmake nvidia-cuda-toolkit python3-pip
# usage: tools/build-windows-clang.sh /path/to/AviSynthPlus/avs_core/include [workdir]
set -euo pipefail
AVS_INC=$(realpath "${1:?path to AviSynth+ avs_core/include}")
R=$(cd "$(dirname "$0")/.." && pwd)
W=$(realpath -m "${2:-$R/build-win}")
mkdir -p "$W"
GCC_DIR=/usr/lib/gcc/x86_64-w64-mingw32/13-posix
TC="--target=x86_64-w64-mingw32 --gcc-install-dir=$GCC_DIR -femulated-tls -D_WIN32_WINNT=0x0A00 -DWINVER=0x0A00"
LINK="-fuse-ld=lld -shared -static -static-libgcc -static-libstdc++ -Wl,--exclude-all-symbols"
CUDA_ARCHS="sm_50 sm_61 sm_75 sm_86 sm_89 sm_90"   # PTX is embedded too: newer GPUs JIT it

# --- NVIDIA Windows runtime pieces (import libs + redistributable DLLs) from PyPI
NV=$W/nv
if [ ! -d "$NV/x" ]; then
  mkdir -p "$NV"
  for p in nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12; do
    python3 -m pip download -q --no-deps --platform win_amd64 --only-binary=:all: "$p==12.9.*" -d "$NV"
  done
  for w in "$NV"/*.whl; do unzip -qo "$w" -d "$NV/x"; done
fi
X=$NV/x/nvidia
if [ ! -f "$NV/libnvrtc.dll.a" ]; then
  { echo "LIBRARY nvrtc64_120_0.dll"; echo "EXPORTS"
    x86_64-w64-mingw32-objdump -p "$X/cuda_nvrtc/bin/nvrtc64_120_0.dll" > "$NV/nvrtc.exports"
    awk '/\[Ordinal\/Name Pointer\] Table/{f=1;next} f&&/^\t\[/{print $NF} f&&/^$/{if(n++)exit}' "$NV/nvrtc.exports"
  } > "$NV/nvrtc.def"
  llvm-dlltool -m i386:x86-64 -d "$NV/nvrtc.def" -l "$NV/libnvrtc.dll.a"
fi

# --- CUDA root for clang: the toolkit headers, with the host math fallbacks of
#     crt/math_functions.hpp disabled for MinGW (they clash with mingw's math.h)
CR=$W/cudaroot
if [ ! -d "$CR" ]; then
  mkdir -p "$CR/include" "$CR/bin"
  dpkg -L nvidia-cuda-dev libcudart12 2>/dev/null | grep '^/usr/include/' | while read -r f; do
    if [ -f "$f" ]; then d=$CR/include/${f#/usr/include/}; mkdir -p "$(dirname "$d")"; cp "$f" "$d"; fi
  done
  ln -s /usr/bin/ptxas /usr/bin/fatbinary /usr/bin/nvlink "$CR/bin/"
  ln -s /usr/lib/cuda/nvvm "$CR/nvvm"
  { echo '#if !defined(__MINGW32__) /* clang CUDA on MinGW: skip host fallbacks that clash with mingw math.h */'
    cat /usr/include/crt/math_functions.hpp
    echo '#elif !defined(BM3D_MINGW_HOST_MATH_STUBS)'
    echo '#define BM3D_MINGW_HOST_MATH_STUBS'
    cat <<'STUBS'
#include <math.h>
static inline float rsqrtf(float a) { return 1.0f / sqrtf(a); }
static inline float rcbrtf(float a) { return 1.0f / cbrtf(a); }
static inline float sinpif(float a) { return sinf(a * 3.14159265358979f); }
static inline float cospif(float a) { return cosf(a * 3.14159265358979f); }
static inline void sincospif(float a, float * s, float * c) { *s = sinpif(a); *c = cospif(a); }
static inline float erfcinvf(float) { return (float) NAN; }
static inline float normcdfinvf(float) { return (float) NAN; }
static inline float normcdff(float a) { return 0.5f * erfcf(-a * 0.70710678f); }
static inline float erfcxf(float a) { return expf(a * a) * erfcf(a); }
STUBS
    echo '#endif'
  } > "$CR/include/crt/math_functions.hpp"
  cp -r "$(python3 -c 'import nvidia, os; print([p for p in nvidia.__path__ if os.path.isdir(p + "/cuda_cccl")][0])')/cuda_cccl/include/nv" "$CR/include/" 2>/dev/null || true
fi

OUT=$W/out; DIST=$R/dist/x64
mkdir -p "$OUT" "$DIST"

# --- CPU (CMake)
cmake -S "$R" -B "$W/cpu" -DCMAKE_TOOLCHAIN_FILE="$R/tools/clang-mingw.cmake" \
  -DCMAKE_BUILD_TYPE=Release -DENABLE_CUDA=OFF -DENABLE_CPU=ON \
  -DAVISYNTH_INCLUDE_DIRECTORY="$AVS_INC" -DCMAKE_CXX_FLAGS="-ffast-math" > "$W/cpu.log"
cmake --build "$W/cpu" -j"$(nproc)" >> "$W/cpu.log"
cp "$W/cpu/cpu_source/BM3DCPU_AVS.dll" "$DIST/"

# --- CUDA RTC (driver API + NVRTC, linked against the DLLs)
clang++ $TC -std=c++20 -O2 -Wno-missing-field-initializers \
  -I"$AVS_INC" -I"$X/cuda_runtime/include" -I"$X/cuda_nvrtc/include" -I"$CR/include" \
  "$R/rtc_source/source.cpp" "$X/cuda_runtime/lib/x64/cuda.lib" "$NV/libnvrtc.dll.a" \
  $LINK -o "$DIST/BM3DCUDA_RTC_AVS.dll"

# --- CUDA (kernels compiled by clang, linked against cudart64_12.dll)
ARCH_FLAGS=$(for a in $CUDA_ARCHS; do printf -- '--cuda-gpu-arch=%s ' "$a"; done)
clang++ $TC -x cuda -std=c++17 -O3 --cuda-path="$CR" $ARCH_FLAGS \
  -Xarch_device -ffast-math -Xarch_device -fcuda-flush-denormals-to-zero \
  -c "$R/source/kernel.cu" -o "$OUT/kernel.o"
clang++ $TC -std=c++20 -O2 -c -I"$AVS_INC" -I"$CR/include" "$R/source/source.cpp" -o "$OUT/glue.o"
clang++ $TC "$OUT/glue.o" "$OUT/kernel.o" "$X/cuda_runtime/lib/x64/cudart.lib" $LINK -o "$DIST/BM3DCUDA_AVS.dll"

# --- NVIDIA redistributables next to the plugins
cp "$X/cuda_runtime/bin/cudart64_12.dll" "$X/cuda_nvrtc/bin/nvrtc64_120_0.dll" \
   "$X"/cuda_nvrtc/bin/nvrtc-builtins64_*.dll "$DIST/"

for f in "$DIST"/BM3D*.dll; do
  x86_64-w64-mingw32-objdump -p "$f" > "$W/imports.txt"
  echo "$(basename "$f"): $(awk '/DLL Name/{printf "%s ", $3}' "$W/imports.txt")"
done

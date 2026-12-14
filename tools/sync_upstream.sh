#!/usr/bin/env bash
# Regenerates the files taken verbatim from VapourSynth-BM3DCUDA.
# usage: tools/sync_upstream.sh /path/to/VapourSynth-BM3DCUDA
# The line ranges below match upstream commit used for this port; after an
# upstream update check that the markers still enclose the intended code.
set -euo pipefail
U=${1:?path to VapourSynth-BM3DCUDA checkout}
R=$(cd "$(dirname "$0")/.." && pwd)

cp "$U/LICENSE" "$R/LICENSE"
cp "$U/cpu_source/cpuid.h" "$R/cpu_source/cpuid.h"
cp "$U/source/kernel.cu" "$R/source/kernel.cu"
cp "$U/rtc_source/kernel.hpp" "$R/rtc_source/kernel.hpp"
cp "$U/hip_source/kernel.hip.cpp" "$R/hip_source/kernel.hip.cpp"
cp "$U/sycl_source/kernel.cpp" "$R/sycl_source/kernel.cpp"

# CPU kernels: everything from "shuffle_up" up to the end of template bm3d()
cpu="$U/cpu_source/source.cpp"
k_begin=$(grep -n '^// shuffle_up' "$cpu" | head -1 | cut -d: -f1)
k_end=$(grep -n '^static void VS_CC BM3DInit' "$cpu" | head -1 | cut -d: -f1)
{
  sed -n 1,43p "$cpu" | sed 's/Implementation and VapourSynth wrapper for BM3DCPU/BM3DCPU kernels (from VapourSynth-BM3DCUDA, unmodified apart from this header)/'
  cat <<'HDR'

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>

#include <immintrin.h>

#ifndef VS_RESTRICT
#   if defined(_MSC_VER)
#       define VS_RESTRICT __restrict
#   else
#       define VS_RESTRICT __restrict__
#   endif
#endif

HDR
  sed -n "${k_begin},$((k_end - 2))p" "$cpu"
} > "$R/cpu_source/kernel.hpp"

# RTC: helpers (macros, Resource, ...) and the NVRTC compile / CUDA graph builders
rtc="$U/rtc_source/source.cpp"
h_begin=$(grep -n '^#ifdef _MSC_VER' "$rtc" | head -1 | cut -d: -f1)
h_end=$(grep -n '^struct BM3DData' "$rtc" | head -1 | cut -d: -f1)
c_begin=$(grep -n '^static std::variant<CUmodule, std::string> compile(' "$rtc" | head -1 | cut -d: -f1)
c_end=$(grep -n '^static inline void Aggregation' "$rtc" | head -1 | cut -d: -f1)
{
  sed -n 1,19p "$rtc" | sed 's/VapourSynth wrapper for BM3DCUDA_RTC/NVRTC compilation and CUDA graph construction for BM3DCUDA_RTC (from VapourSynth-BM3DCUDA, unmodified apart from this header)/'
  cat <<'HDR'
#pragma once

#include <algorithm>
#include <atomic>
#include <array>
#include <cctype>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <cstring>
#include <ios>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <cuda.h>
#include <nvrtc.h>

#include "kernel.hpp"

HDR
  sed -n "${h_begin},$((h_end - 1))p" "$rtc"
  sed -n "${c_begin},$((c_end - 1))p" "$rtc"
} > "$R/rtc_source/rtc_core.hpp"

echo "synced from $U ($(git -C "$U" rev-parse --short HEAD 2>/dev/null || echo unknown))"

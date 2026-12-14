# AviSynth-BM3DCUDA

BM3D / V-BM3D denoising for **AviSynth+**, ported from
[VapourSynth-BM3DCUDA](https://github.com/WolframRhodium/VapourSynth-BM3DCUDA)
(Copyright © 2021 WolframRhodium, GPL-2.0-or-later) at upstream version 2.6
(commit `b28d362`).

The GPU kernels and CPU (AVX2) kernels are the upstream code, unchanged; only the
host-side glue was rewritten for the AviSynth+ API. The CPU backend produces output
bit-identical to the VapourSynth `bm3dcpu` plugin.

## Backends

| Plugin file | Functions | Requirement |
|---|---|---|
| `bm3dcpu` | `BM3D_CPU`, `BM3Dv2_CPU` | CPU with AVX2 |
| `bm3dcuda` | `BM3D_CUDA`, `BM3Dv2_CUDA` | NVIDIA GPU (see the CUDA architectures in the build) |
| `bm3dcuda_rtc` | `BM3D_RTC`, `BM3Dv2_RTC` | NVIDIA GPU; kernels compiled at run time with NVRTC |
| `bm3dhip` | `BM3D_HIP`, `BM3Dv2_HIP` | AMD GPU (ROCm / HIP SDK) |
| `bm3dsycl` | `BM3D_SYCL`, `BM3Dv2_SYCL`, `BM3D_SYCL_DeviceInfo` | SYCL device (Intel oneAPI DPC++) |

Every plugin also registers `BM3D_VAggregate` (the same code in each, so loading
several plugins is fine).

AviSynth+ 3.7 or newer is recommended (frame properties are used to pass V-BM3D
information between filters; older interfaces still work but `BM3D_VAggregate`
then needs `planes`).

## Usage

```
BM3D_xxx(clip clip, clip "ref", float[] "sigma", int[] "block_step", int[] "bm_range",
         int "radius", int[] "ps_num", int[] "ps_range", bool "chroma", bool "zero_init",
         # GPU backends:
         int "device_id", bool "fast", int "extractor_exp",
         # RTC only:
         string[] "bm_error_s", string[] "transform_2d_s", string[] "transform_1d_s")

BM3Dv2_xxx(... same arguments ...,
           # CUDA and RTC only:
           string "temporal_mode", int "rolling_chunk",
           int "rolling_cache_chunks", int "rolling_cache_limit")

BM3D_VAggregate(clip clip, clip "src", int[] "planes", int "radius")
```

The input must be 32-bit float planar: `Y32`, `YUV420PS`/`YUV422PS`/`YUV444PS`
(and their alpha variants), or planar RGB(A) float. Alpha is never filtered; it is
copied from the source.

Array arguments take one value per plane (`sigma=[5, 3, 3]`) or a single value
(`sigma=5`); missing entries repeat the previous one. Planes are ordered Y,U,V for
YUV and **R,G,B** for planar RGB.

Typical scripts:

```
# spatial, basic + final estimate
src   = last.ConvertBits(32)
basic = src.BM3Dv2_CUDA(sigma=[3, 2, 2])
final = src.BM3Dv2_CUDA(ref=basic, sigma=[3, 2, 2])

# temporal (V-BM3D), one call per estimate
vbasic = src.BM3Dv2_CUDA(sigma=3, radius=2)
vfinal = src.BM3Dv2_CUDA(ref=vbasic, sigma=3, radius=2)

# the same with the low-level interface
vbasic = src.BM3D_CPU(sigma=3, radius=2).BM3D_VAggregate(src)
vfinal = src.BM3D_CPU(ref=vbasic, sigma=3, radius=2).BM3D_VAggregate(src)

# CBM3D on YUV444, chroma matched on luma
src.ConvertToYUV444().BM3Dv2_RTC(sigma=[3, 3, 3], chroma=true)
```

Add `Prefetch(n)` as usual; all filters are `MT_NICE_FILTER`. GPU filters limit
themselves to the number of resource sets set by `fast` (4 when true, 1 when false).

### Parameters

- **clip**: input clip.
- **ref**: reference clip (same format, size and length). Used for block matching and
  as the pilot for empirical Wiener filtering, i.e. the "final" estimate.
- **sigma**: denoising strength per plane. Default `3`. A plane with `sigma=0` is not
  processed (copied from the source).
- **block_step**, **bm_range**, **radius**, **ps_num**, **ps_range**: as in
  VapourSynth-BM3D. Defaults `8`, `9`, `0`, `2`, `4`. Lowering `block_step` reduces
  blocking artifacts at the cost of speed. A large `ps_num` is not recommended.
- **chroma**: CBM3D. Requires YUV444; block matching on Y is used for U and V, and only
  the first value of the per-plane arguments is used. Default `false`.
- **zero_init**: zero the unprocessed planes of the V-BM3D intermediate clip. Default `true`.
- **device_id**: GPU to use. Default `0`.
- **fast**: multi-threaded transfers between CPU and GPU at the cost of 4x GPU memory.
  Default `true`.
- **extractor_exp**: deterministic (bitwise reproducible) GPU output via pre-rounding;
  use a positive value ≥ 3. Default `0` (off).
- **bm_error_s** (RTC): block-matching cost: `ssd`, `sad`, `zssd`, `zsad`, `ssd/norm`.
- **transform_2d_s**, **transform_1d_s** (RTC): `dct`, `haar`, `wht`, `bior1.5`.
- **temporal_mode** (`BM3Dv2_CUDA` / `BM3Dv2_RTC`): `"rolling"` (default when
  `radius > 0`) or `"legacy"` (BM3D + VAggregate).
- **rolling_chunk**, **rolling_cache_chunks**, **rolling_cache_limit**: rolling mode
  tuning, all in `[1, 64]`, defaults `4`, `1`, `16`. For linear encoding,
  `rolling_chunk=16` favours throughput; for scrubbing in an editor,
  `rolling_chunk=4, rolling_cache_chunks=2` is a lower-latency start. See upstream
  notes for details.

### BM3D with radius > 0 and BM3D_VAggregate

`BM3D_xxx(radius=r)` with `r > 0` returns the V-BM3D intermediate clip: the same
format, `2 * (2r + 1)` times as tall. Pass it to `BM3D_VAggregate`; `BM3Dv2_xxx` does
both steps for you.

- `BM3D_VAggregate(src=...)` with the original clip (as upstream): planes that were
  not processed, alpha and frame properties come from `src`. `radius` is derived from
  the clip heights.
- `BM3D_VAggregate(radius=r)` without `src`: the form used by the earlier AviSynth
  port (`BM3D_CUDA(sigma=0.5, radius=2).BM3D_VAggregate(radius=2)`), so existing
  scripts such as SMDegrain keep working. Without `src`, unprocessed planes and alpha
  are output as 0, so give `src` when a plane has `sigma=0`. `radius` may be omitted
  if the clip carries the `BM3D_V_radius` frame property (set by BM3D).

`planes` (logical indices: 0,1,2 = Y,U,V or R,G,B) is optional; by default the
processed planes are read from the `BM3D_V_process` frame property set by BM3D.

### BM3D_SYCL_DeviceInfo

`BM3D_SYCL_DeviceInfo(int "device_id")` returns a multi-line string describing the
SYCL device (e.g. show it with `Subtitle(..., lsp=0)`).

## Replacing the earlier AviSynth port

WolframRhodium's earlier AviSynth build (`BM3DCUDA_AVS` test10, 2021) used the same
function names. On Windows this port's DLLs keep its file names (`BM3DCPU_AVS.dll`,
`BM3DCUDA_AVS.dll`, plus `BM3DCUDA_RTC_AVS.dll`, `BM3DHIP_AVS.dll`, `BM3DSYCL_AVS.dll`).
Delete the old `BM3D_VAggregate_AVS.dll`: `BM3D_VAggregate` is now inside every plugin.

## Differences from the VapourSynth plugin

- Function names carry the backend (`BM3D_CUDA` instead of `bm3dcuda.BM3D`), and
  `VAggregate` is `BM3D_VAggregate`.
- `BM3D_VAggregate` accepts upstream's `src` form and the earlier AviSynth port's
  `radius` form; `planes` is optional (see above).
- Input planes with any pitch are accepted (e.g. after `Crop`); upstream assumes equal
  strides for source, reference and output frames.
- Upstream `bm3dcpu.BM3Dv2` with `radius > 0` fails on greyscale input; it works here.
- The CPU backend is built as one AVX2 DLL instead of one DLL per `-mtune` target,
  because AviSynth+ autoloads every plugin in its folder.

## Building

Requirements: CMake ≥ 3.20, a C++20 compiler, AviSynth+ headers
(`avs_core/include` of the AviSynth+ source tree, or an installed SDK), plus the
toolkit of each GPU backend you enable.

```
git clone --depth 1 https://github.com/AviSynth/AviSynthPlus.git avsplus
cmake -S . -B build -G Ninja -D CMAKE_BUILD_TYPE=Release \
      -D AVISYNTH_INCLUDE_DIRECTORY=avsplus/avs_core/include \
      -D ENABLE_CPU=ON -D ENABLE_CUDA=ON \
      -D CMAKE_CUDA_ARCHITECTURES="75;86-real;89-real;120-real"
cmake --build build
cmake --install build --prefix install
```

Options: `ENABLE_CPU` (ON), `ENABLE_CUDA` (ON, builds CUDA and RTC), `ENABLE_HIP`
(OFF), `ENABLE_SYCL` (OFF), `USE_NVRTC_STATIC` (ON, links NVRTC statically into the
RTC plugin, needs CUDA ≥ 11.5). HIP and SYCL builds use the same toolchain setup as
upstream (`find_package(HIP)` / `find_package(IntelSYCL)`).

### Windows binaries with clang (cross-build from Linux)

`tools/build-windows-clang.sh /path/to/AviSynthPlus/avs_core/include` builds
`BM3DCPU_AVS.dll`, `BM3DCUDA_AVS.dll` and `BM3DCUDA_RTC_AVS.dll` with clang targeting
MinGW-w64 (no MSVC), and puts them with the NVIDIA runtime DLLs they need
(`cudart64_12.dll`, `nvrtc64_120_0.dll`, `nvrtc-builtins64_129.dll`, taken from
NVIDIA's PyPI wheels) into `dist/x64`. The CUDA kernels are compiled by clang for
sm_50, 61, 75, 86, 89 and 90, with PTX that newer GPUs compile when the plugin
first loads. See the script header for the packages it needs.

The GitHub Actions workflow `.github/workflows/windows.yml` builds the CPU, CUDA and
RTC plugins for Windows x64. It runs only when started by hand; the release tag is
typed in at run time (leave it empty to only build).

## Source layout

- `common/avs_common.hpp`: AviSynth+ glue shared by all backends (argument parsing,
  `BM3D_VAggregate`, `BM3Dv2` composition, rolling cache).
- `*/source.cpp`: backend glue.
- Taken verbatim from upstream: `source/kernel.cu`, `rtc_source/kernel.hpp`,
  `hip_source/kernel.hip.cpp`, `sycl_source/kernel.cpp`, `cpu_source/cpuid.h`, plus
  the extracted `cpu_source/kernel.hpp` and `rtc_source/rtc_core.hpp`.
  `tools/sync_upstream.sh /path/to/VapourSynth-BM3DCUDA` regenerates them.

## License

GPL-2.0-or-later, as upstream. See `LICENSE`.

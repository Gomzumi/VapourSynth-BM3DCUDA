# Tests

Linux-only harness used during the port. Everything compares raw float output.

- `host.cpp`: minimal AviSynth+ host. Feeds a raw float file as `src`, evaluates a
  script, dumps every output plane (Y,U,V or R,G,B order).
- `vshost.cpp`: runs the *upstream* VapourSynth plugin (API 3) through the
  VapourSynth R72 C API (R73+ dropped API 3 plugins), same raw in/out format.
- `run_tests.py`: `BM3D_CPU` / `BM3Dv2_CPU` / `BM3D_VAggregate` against upstream
  `bm3dcpu` (expects bit-identical output). Covers grey, 4:2:0, CBM3D 4:4:4, planar RGB,
  basic/final, radius 0/1/2, explicit and property-driven VAggregate, cropped input
  (pitch mismatch) and `Prefetch`.
- `fake_cuda.cpp`: a fake CUDA runtime whose "graphs" run the upstream CPU kernels on
  the staged host buffers (legacy and rolling layouts). Linking a GPU glue file
  against it checks staging, plane mapping, pitches, resource pooling and the rolling
  cache without a GPU: `run_gpu_fake.py` / `run_hip_fake.py` expect output
  bit-identical to `BM3D_CPU`. The HIP glue is built through a header shim that maps
  the HIP names used to CUDA.

Paths in the scripts (`/tmp/b/libbm3dcpu.so`, `/tmp/b/libvsbm3dcpu.so`, ...) are the
ones used when the port was made; adjust them for your machine.

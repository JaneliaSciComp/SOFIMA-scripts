# Reproducing `/nrs/cellmap/arthurb/aphid/final3` and Its Transformations

This document specifies the exact code versions, environment, parameters, per-slice overrides, verification procedure, and coordinate reverse-mapping equations used to generate:

```
/nrs/cellmap/arthurb/aphid/final3/multiscale.patch256,128,64.stride64,32,16.scales12.k00.01.k0.1.zarr
```

and all intermediate Step 1 (XY tile-stitching) and Step 2 (Z-plane alignment) transformations, so that any aligned coordinate can be mapped back to the raw unstitched MultiSEM tiles (`reverse-map.jl`, Section **5B**). The procedure reproduces the volume **bit-for-bit across `z = 1280 .. 19379`**. What was checked:

- **`z = 1280 .. 5631` (Z-chunks `20 .. 87`):** every compressed chunk file of the re-warped volume is byte-identical to the original (`1,299,261 / 1,299,261` files, `957 GB`).
- **`z = 5632 .. 19379`:** in 7 full Z-chunks (`122, 146, 161, 249, 250, 251, 302`) every voxel is identical, with `142,096` of the `142,479` compressed chunk files byte-identical (the other `383`, in Z-chunk `302`, differ only on `z = 19380`, see the boundary note in Section **4**), and `2,400` random `128 × 128` chunks re-warped on `393` other slices have `0` voxel mismatches.
- **Every slice:** the regenerated stitched plane, `flow`, `mesh`, and `invmap` have the same compressed file sizes as the originals, which the Starfish file-system index recorded in March 2026 before the originals were deleted (`18,101` stitched planes; `18,100` planes each of `flow`, `mesh`, `invmap`).

See Section **5A** for how these checks were run.

---

## 1. Input Dataset Specification

- **Render Web Service Stack:**
  `http://em-services-1.int.janelia.org:8080/render-ws/v1/owner/cellmap/project/jrc_aphid_salivary_1/stack/v3_acquire`
- **Z-Slice Range (0-based):** `minz = 1280`, `maxz = 19380` (`18,101` slices; total stack `nz = 19381`).
- **Tile Layout (`2 x 3` grid in `(y, x)`):**
  - Row `y = 0`: `(0, 0) -> "0-0-0"`, `(1, 0) -> "0-0-1"`, `(2, 0) -> "0-0-2"`
  - Row `y = 1`: `(0, 1) -> "0-1-0"`, `(1, 1) -> "0-1-1"`, `(2, 1) -> "0-1-2"`
- **Raw Tile Dimensions at `s0` (`mipmap.0`):** `(height, width) = (8250, 7042)` (`uint8`), `crop = ((0, None), (0, None))`.
- **Stitched Canvas Dimensions at `s0`:** `[Z, Y, X] = [19381, 16500, 21126]` (`uint8`).

---

## 2. Pinned Software & Repository Versions

1. **`SOFIMA-scripts` repository** (`https://github.com/JaneliaSciComp/SOFIMA-scripts`, checked out here as `multisem`):
   - Branch: `repro-aphid-final3`, branched from commit `3fe56cf02a7736c541e4f10f5b8d620c51aec002` (`"fix missing warped tiles"`). The branch leaves the numerics of stitching, alignment, and warping unchanged. What it adds or changes:
     - `1-plane-stitch.py` / `.sh`: the `--overlaps` and `--coarse-offsets` options used in Section **3** (the base commit hard-coded `overlaps = 100,200,400,800`), and saving of the Step 1 tile meshes and inverse maps.
     - `N-planes-align.sh`: flow jobs request `-n4` instead of `-n2`, stages whose log already says `Successfully` are skipped on re-submission, and Julia is called as `$HOME/.juliaup/bin/julia +1.12 --project=.`.
     - The aphid data loaders: retries on HTTP requests to the render service, and an explicit `UInt8` fill value in `create_warp` (the `.zarray` it writes is unchanged).
     - New: `verify-zarr.jl`, `reverse-map.jl`, `environment-aphid-final3.yaml`, `Manifest.toml`.
   - **Important:** Do *not* use commits after `3fe56cf` on `main` (commit `89afedb` added resin-masking arguments; commit `20093d4` changed `.sh` plugin sourcing).
2. **`sofima` fork, branch `useme5`** (`https://github.com/bjarthur/sofima`, commit `252d086a0b0083d21e2761ab175d1d01fa48cd03`), cloned into `./sofima` in the repo root:
   - The clone's top level *is* the `sofima` package, so every script run from the repo root imports it via `sys.path[0]`, ahead of the upstream `sofima` that the conda environment installs only for its dependencies.
   - **What `useme5` changes relative to upstream `sofima`** (it forked from upstream `main` at `8bd2a63`):
     1. `map_utils.invert_map(..., parallelism, verbose)` (`bja/parainvmap`): parallelizes 2D Delaunay (`Qhull`) coordinate-map inversion across Z-slices with `ProcessPoolExecutor`. `N-planes-invmap.py` passes `parallelism`, so the pipeline does not run with upstream `sofima`.
     2. `map_utils.resample_map(..., verbose, parallelism)` (`bja/pararesample`): the same for 2D coordinate-map resampling. `N-planes-flow.py` calls it with the default `parallelism = 1`.
     3. `processor/maps.py` (`ReconcileCrossBlockMaps`, `bja/reconcilexblock2`): uses `compose_maps_fast` and takes `parallelism` / `verbose` arguments. This module is not imported by any script in this procedure.
3. **Python / Conda environment (`multi-sem` on LSF `-q gpu_l4`, NVIDIA L4 GPUs):**
   - Python `3.13.2`, `jax 0.4.35` / `jaxlib 0.4.35` (conda-forge CUDA build `cuda126py313h84abe23_200`, `cuda-version 12.8`, `cudnn 9.7.1.26`), `numpy 2.2.3`, `scipy 1.15.2`, `h5py 3.14.0`, `scikit-image 0.25.2`, `opencv-python (cv2) 4.11.0.86`, `tensorstore 0.1.80`, `connectomics 20250606`.
   - Create it from the committed `environment-aphid-final3.yaml`, a full `conda env export` (linux-64, with build strings, conda-forge only) of the environment that produced the regeneration:
     ```zsh
     CONDA_OVERRIDE_CUDA=12.8 conda env create -f environment-aphid-final3.yaml    # creates the env named `multi-sem` (~6.5 GB)
     ```
     The environment must keep the name `multi-sem`: `1-plane-stitch.sh` and `N-planes-align.sh` submit their jobs as `conda run -n multi-sem ...`.

     `CONDA_OVERRIDE_CUDA=12.8` is needed when the command is run on a host without an NVIDIA GPU (e.g. a login node): the CUDA build of `jaxlib` depends on conda's `__cuda` virtual package, and without the override the solve stops with `jaxlib ==0.4.35 cuda126... requires __cuda, which is missing on the system`. On a GPU host the override is harmless.
   - Do **not** use the repository's generic `environment.yaml` for this reproduction: it leaves `jax`, `scipy`, `opencv`, and `tensorstore` unpinned and pins `numpy==2.2.6`.
   - Sanity check (versions must match the list above):
     ```zsh
     conda run -n multi-sem python -c "import sys, jax, jaxlib, numpy, scipy, cv2, h5py, skimage, importlib.metadata as m; print(sys.version.split()[0], jax.__version__, jaxlib.__version__, numpy.__version__, scipy.__version__, cv2.__version__, h5py.__version__, skimage.__version__, m.version('tensorstore'), m.version('connectomics'))"
     # 3.13.2 0.4.35 0.4.35 2.2.3 1.15.2 4.11.0 3.14.0 0.25.2 0.1.80 20250606
     ```
4. **Julia environment (`julia +1.12 --project=.` via [`juliaup`](https://github.com/JuliaLang/juliaup)):**
   - Install `juliaup` and the `1.12` channel if not already present (see https://julialang.org/downloads/). Keep the default install location under your home directory: `N-planes-align.sh` calls `$HOME/.juliaup/bin/julia +1.12 --project=.`.
     ```zsh
     curl -fsSL https://install.julialang.org | sh -s -- -y
     ~/.juliaup/bin/juliaup add 1.12
     ```
   - Julia `1.12.x` (`1.12.6` / `1.12.7`) pinned via the repository's committed `Project.toml` and `Manifest.toml` (`Zarr v0.10.1`, `CodecZstd v0.8.7`, `Interpolations v0.16.2`, `ImageTransformations v0.10.2`, `DiskArrays v0.4.21`, `OffsetArrays v1.17.0`, `StaticArrays v1.9.18`, `Morton v0.1.1`, `ProgressMeter v1.11.0`).
   - *Zarr version note:* the Nov–Dec 2026 regeneration itself ran with a fork build of `Zarr v0.10.0` (`https://github.com/bjarthur/Zarr.jl`, branch `bja/meta`) and `DiskArrays v0.4.19`. That branch no longer exists on GitHub, so a `Manifest.toml` pinning it cannot be instantiated on a clean machine (`Did not find tree_hash 16da23ca...`). The fork's only change (`zcreate` no longer allocates a full-size dummy array, which for this `21126 × 16500 × 19381` volume would be 6.7 TB) is part of registered `Zarr v0.10.1`, which in turn requires `DiskArrays >= 0.4.21` and `OrderedCollections >= 1.8.2`; the `Manifest.toml` now pins those and leaves every other package unchanged. Checked against the reference with the updated `Manifest.toml`: `create_warp` writes an identical `.zarray`, re-compressed reference chunks are byte-identical (`7 / 7`), and re-warping `88` chunks on `11` slices across `z = 5598 .. 19379` through `DiskArrays.cache` gives `0` voxel mismatches.
   - **Why Julia is used alongside Python:** Python (`JAX` / `SOFIMA`) handles GPU cross-correlation and spring-mesh relaxation, while Julia handles full-resolution Step-2 image warping (`N-planes-warp.jl` + `warp.jl`), Zarr verification (`verify-zarr.jl`), and point reverse-mapping (`reverse-map.jl`). `warp.jl` implements its own Lanczos-4 interpolation (`Lanczos4OpenCVFaithful`) rather than calling OpenCV's `cv2.remap`, for two reasons: it could be made faster in Julia, and it has no `32,767`-pixel limit on image dimensions, which `cv2.remap` does. This volume's `21126 × 16500` canvas is under that limit, but larger future datasets will not be. The kernel evaluates OpenCV-identical Lanczos-4 weights via a `sincos` recurrence, and chunks are warped in Morton (Z-order) order across native threads (`Threads.@threads :greedy`), reading through a `DiskArrays` cache. Writing `reverse-map.jl` in Julia lets it evaluate the same `Interpolations.jl` `BSpline(Linear())` grid as `warp.jl`.

### Worktree Setup from Clean Git Clones
```zsh
git clone -b repro-aphid-final3 https://github.com/JaneliaSciComp/SOFIMA-scripts.git multisem
cd multisem

# Clone ./sofima (useme5 branch) at the exact pinned commit:
git clone -b useme5 https://github.com/bjarthur/sofima.git ./sofima
git -C ./sofima checkout 252d086a0b0083d21e2761ab175d1d01fa48cd03

# Create the pinned `multi-sem` conda environment (see item 3 above for CONDA_OVERRIDE_CUDA):
CONDA_OVERRIDE_CUDA=12.8 conda env create -f environment-aphid-final3.yaml

# Instantiate Project.toml and Manifest.toml for Julia 1.12:
~/.juliaup/bin/julia +1.12 --project=. -e 'using Pkg; Pkg.instantiate()'
```

---

## 3. Step 1: Stitching XY Tiles into 2D Planes

All LSF submissions must be run from an LSF submit host (e.g., `ssh login1`).

### Paths Used in Sections 3–5
Set these once in the shell you run the commands below from. **`OUT_STITCH` and `OUT_ALIGN` must be new, empty directories**, separate from the reference:

```zsh
PARAMS=patch256,128,64.stride64,32,16.scales12.k00.01.k0.1

# Surviving original alignment -- READ-ONLY. $REF/multiscale.$PARAMS.zarr is the volume being reproduced:
REF=/nrs/cellmap/arthurb/aphid/final3

# Fresh output directories for this reproduction (any new paths will do; each needs several TB free):
OUT_STITCH=/nrs/cellmap/arthurb/aphid/final-regen     # Step 1 outputs
OUT_ALIGN=/nrs/cellmap/arthurb/aphid/final3-regen     # Step 2 outputs
```

Do **not** set `OUT_STITCH=/nrs/cellmap/arthurb/aphid/final` or `OUT_ALIGN=/nrs/cellmap/arthurb/aphid/final3`. Those directories already hold the validated products of this procedure: the Nov–Dec 2026 regeneration was run into `final-regen` / `final3-regen` with an earlier version of this procedure, after which `final-regen` was renamed to `final`, and `flow`, `mesh`, and `invmap` were moved from `final3-regen` into `final3` next to the original `multiscale.$PARAMS.zarr` (with `stitched*.zarr` symlinks to `../final`). On 2026-12-04 the 14 Step 1 planes listed in **3D**, and the `flow`, `mesh`, and `invmap` planes that depend on them (`z = 1280 .. 5597`), were replaced there with exact ones made as described below. Re-running into them would overwrite the validated Step 1 planes and Step 2 transforms in place (on a marginal slice a run can draw a different coarse offset, see **3C**), and `N-planes-align.sh` would finish by moving a newly warped volume *inside* the reference `multiscale.$PARAMS.zarr/s0` directory.

### 3A. Main Stack (`z = 1280 .. 19380`)
The initial full-stack stitch (Jan 20–23, 2026, commit `9b96fb4`) used `overlaps_s0 = (100, 200)` (`(50, 100)` at `scale=1`):

```zsh
# 1. Run z=1280 first (or let LSB_JOBINDEX==1280 write .zarray metadata):
./1-plane-stitch.sh 1 64 4 0.01 0.1 150,50,150,50 1280 19380 $OUT_STITCH 1024 100,200
```

**Parameters:**
- `scale = 1` (computes rigid + elastic tile flow/mesh on `mipmap.1`; renders tiles at `mipmap.0` with effective stride `4 * 2^1 = 8` px)
- `patch_size = 64`, `stride = 4` (at `scale = 1`)
- `k0 = 0.01`, `k = 0.1`
- `margins = 150,50,150,50` `(top, bottom, left, right)` cropped from each raw tile edge during rendering
- `MIN_Z = 1280`, `MAX_Z = 19380`
- `chunk_size = 1024` (`stitched.s0.zarr` chunks `[1, 1024, 1024]`)
- `overlaps = 100,200` (in `s0` pixels)

### 3B. Per-Slice Overrides
Wait for Step 3A to complete (so `$OUT_STITCH/stitched.s0.zarr/.zarray` already exists, causing `1-plane-stitch.sh` to set `write_metadata=0` automatically). Sixteen slices are then re-stitched; every other slice keeps its 3A plane.

1. **2 wider-overlap slices (`patch_size = 64`, `margins = 150,50,150,50`, `overlaps = 100,200,400,800`)** — the original planes for these two came from a Feb 18, 2026 re-stitch with the wider overlap list:
   - **`z = 15990, 16004`**

```zsh
for z in 15990 16004; do
    ./1-plane-stitch.sh 1 64 4 0.01 0.1 150,50,150,50 $z $z $OUT_STITCH 1024 100,200,400,800
done
```

   Do **not** use the wider list on any other slice. Earlier versions of this document also applied it to `z = 2111, 2129, 2137, 2172, 2523, 2988, 3369, 3792, 4132, 4525, 4780, 7819`, on the belief that `overlaps = 100,200` had returned `inf` coarse offsets for them. The LSF accounting file (`/misc/lsf/work/Janelia/logdir/lsb.acct`) shows that each of the twelve ran once, on Jan 20, 2026, with plain `100,200`, and succeeded. The wider list changes the coarse offsets on `2111, 2129, 2172, 2523, 3792, 4525, 4780` and does not reproduce their original planes; the 3A command already does, for all twelve.

2. **1 single-overlap `800` slice (`patch_size = 64`, `margins = 150,50,150,50`, `overlaps = 800`)** — on `z = 9394`, `overlaps = 100,200,400,800` falsely matched resin at `overlap = 400` (`cx = -84.0` at `s1`), so `overlaps = 800` was used:
   - **`z = 9394`**

```zsh
./1-plane-stitch.sh 1 64 4 0.01 0.1 150,50,150,50 9394 9394 $OUT_STITCH 1024 800
```

3. **4 smaller-patch slices (`patch_size = 32`, `margins = 150,50,50,10`, `overlaps = 100,200,400,800`)** — re-stitched Feb 18 – Mar 12, 2026 (commit `bf7d02a` / `3fe56cf`) for slices that still returned `inf` coarse offsets at `patch_size = 64`:
   - **`z = 5528, 15991, 16005, 16068`**

```zsh
for z in 5528 15991 16005 16068; do
    ./1-plane-stitch.sh 1 32 4 0.01 0.1 150,50,50,10 $z $z $OUT_STITCH 1024 100,200,400,800
done
```

4. **9 slices with one tile pair's coarse offset pinned (`patch_size = 64`, `margins = 150,50,150,50`, `overlaps = 100,200`, plus `--coarse-offsets`)** — on these slices one horizontally adjacent tile pair overlaps mostly in resin, and the coarse offset estimated for that pair is not the same on every run (see **3C**). `--coarse-offsets` (the optional 12th argument of `1-plane-stitch.sh`) overwrites the estimate for the named pair with the value the original plane was made with; the other six pairs keep their estimates. `H,x,y` is the pair `(x, y) -> (x+1, y)`, and the value is `<x offset>:<y offset>` in pixels at `scale = 1`:

   | `z` | Pair | Pinned offset (original plane) | What the current code usually estimates |
   | :--- | :--- | :--- | :--- |
   | `2165` | `H,1,1` | `-110:1` | `-84:1` |
   | `3900` | `H,1,1` | `-109:0` | `-84:5` |
   | `4234` | `H,0,1` | `-72:-5` | `-109:-3` |
   | `4770` | `H,1,1` | `-110:1` | `-84:1` |
   | `5137` | `H,0,1` | `-84:-7` | the same (occasionally `-110:-2`) |
   | `5288` | `H,0,0` | `-72:-1` | `-106:-3` |
   | `5597` | `H,0,0` | `-76:-10` | `-107:-3` |
   | `6620` | `H,1,1` | `-109:0` | `-84:-2` |
   | `6623` | `H,1,1` | `-84:-5` | the same (occasionally `-109:0`) |

```zsh
typeset -A PIN=(2165 'H,1,1=-110:1' 3900 'H,1,1=-109:0' 4234 'H,0,1=-72:-5' 4770 'H,1,1=-110:1' 5137 'H,0,1=-84:-7'
                5288 'H,0,0=-72:-1' 5597 'H,0,0=-76:-10' 6620 'H,1,1=-109:0' 6623 'H,1,1=-84:-5')
for z in ${(kn)PIN}; do
    ./1-plane-stitch.sh 1 64 4 0.01 0.1 150,50,150,50 $z $z $OUT_STITCH 1024 100,200 $PIN[$z]
done
```

   Each job's log (`$OUT_STITCH/logs/stitched.<z>.s1.log`) prints the offsets it used as `cx = [<x offsets>, <y offsets>]` for the `H` pairs and `cy = [<x offsets>, <y offsets>]` for the `V` pairs, each laid out as the two tile rows (`nan` where there is no neighbour). On `z = 5137` and `6623` the pin only guards against the occasional alternate. On `z = 5597` the pinned offset leaves a `22 × 155 px` zero-pixel tear at the seam near `x ≈ 7080`, `y = 6704 .. 6859`; the original plane has the same tear. (`z = 6620` can equally be made with `overlaps = 200,400` and no pin, which is how earlier versions of this document did it; the plane is the same.)

### 3C. Note on Run-to-Run Variation of the Coarse Tile-Pair Offsets
- **What varies.** The only step of this pipeline found to differ between runs is the coarse tile-pair offset from `stitch_rigid.compute_coarse_offsets`. `sofima.flow_field._batched_peaks` finds correlation peaks with a max filter built on `jax.lax.conv_general_dilated_patches`, and XLA chooses the GPU convolution algorithm at run time by autotuning. Where a tile pair's correlation at the first overlap tried (`100 px`) is marginal — mostly resin — a different algorithm changes which samples pass the `img == img_max` test, and so whether the search stops at that overlap or goes on to the next. The two outcomes are whole-pixel offsets tens of pixels apart (the table in **3B**), not rounding noise.
- **How often.** Rarely. The original Jan 2026 run drew the less usual value on 7 of `18,101` slices (the rows of the **3B** table whose two columns differ), and the Nov 2026 regeneration drew it on 2 (`z = 5137` and `6623`). With `XLA_FLAGS=--xla_gpu_autotune_level=1`, repeated runs of each of those nine slices return both values. At the default autotune level, 130+ repeated runs of them on `h08*`, `e10*`, and `e11*` hosts all returned the usual value, as did the CPU. The `gpu_l4` host group (`h08*` Sapphire Rapids vs `e10*` / `e11*` Emerald Rapids, same `NVIDIA L4` GPUs and drivers) makes no difference.
- **`XLA_FLAGS=--xla_gpu_deterministic_ops=true` is not a fix:** `compute_coarse_offsets` aborts under it.
- **Everything else is deterministic.** Given the same coarse offsets, the rest of Step 1 (fine flow, `mesh.relax_mesh`, rendering) and all of Step 2 gave byte-identical output in every test. Earlier versions of this document attributed the `z = 6623` variation to GPU reduction order inside the FIRE integrator of `mesh.relax_mesh`; that was wrong, the two `z = 6623` planes come from the two coarse offsets in the table.
- **What this means for a fresh run.** A slice outside the **3B** table can, rarely, draw an unusual offset. Section **5A** detects it: the Z-chunk containing the slice fails, as do the chunks the Step 2 cascade reaches after it (those farther from `z = 10330`). The validated Step 1 planes are kept in `/nrs/cellmap/arthurb/aphid/final/stitched.s0.zarr`, so a single slice can also be compared directly, here `z = 6623`:
  ```zsh
  ~/.juliaup/bin/julia +1.12 --project=. -t auto ./verify-zarr.jl \
      /nrs/cellmap/arthurb/aphid/final/stitched.s0.zarr $OUT_STITCH/stitched.s0.zarr --z-chunks 6623
  ```
  For a slice outside the table the usual estimate is the right one, so re-running that slice's stitch job fixes it.

### 3D. The 14 Step 1 Planes Corrected on 2026-12-04
The Nov 2026 regeneration at first produced 14 Step 1 planes that differed from the originals, all in the lower stack:

- `z = 2111, 2129, 2172, 2523, 3792, 4525, 4780` — re-stitched with the wider overlap list, which they should not have been (**3B**, item 1);
- `z = 2165, 3900, 4234, 4770, 5137, 5288, 5597` — one tile pair with a different coarse offset (**3B**, item 4).

They were found by comparing the compressed chunk sizes of every regenerated plane with those of the original, which Starfish still had on record; no other plane in `z = 1280 .. 19380` differs. The 14 were re-stitched as in **3A** / **3B** and put in `aphid/final` on 2026-12-04. Because Step 2 (`N-planes-mesh.py`) relaxes sequentially outward from `midz = 10330`, the difference at `z = 5597` had propagated into every slice below it; with the 14 planes corrected, the standard Step 2 of Section **4** is exact down to `z = 1280`.

Earlier versions of this document listed 17 slices here as not reproducible. Of those, `z = 2109, 2164, 4523, 5287` never differed at Step 1, and `z = 4525` was missing from the list.

### Step 1 Outputs Written to `$OUT_STITCH`
1. `stitched.s0.zarr` — `uint8`, C-order `[19381, 16500, 21126]`, chunks `[1, 1024, 1024]`, Zstd level 3.
2. `stitched-mesh.s0.zarr` — `float32`, C-order `[19381, 6, 2, 1031, 880]`, forward `s0` coordinate maps (`stride_s0 = 8` px) for the 6 tiles.
3. `stitched-invmap.s0.zarr` — `float32`, C-order `[19381, 6, 2, 1280, 1152]`, per-tile absolute inverse coordinate maps `(x_raw, y_raw)` padded with `NaN`.
4. `stitched-invmap-box.s0.zarr` — `int32`, C-order `[19381, 6, 9]`, per-tile grid origins and margins `[x0_grid, y0_grid, w_valid, h_valid, stride_s0, margin_top, margin_bottom, margin_left, margin_right]`.

---

## 4. Step 2: Aligning Adjacent Z Planes & Building Multiscale Pyramid

Symlink the Step 1 outputs into the new, empty `$OUT_ALIGN` (see **Paths Used in Sections 3–5**; it must not be `$REF`) and run `N-planes-align.sh`:

```zsh
mkdir -p $OUT_ALIGN
ln -s $OUT_STITCH/stitched.s0.zarr $OUT_ALIGN/stitched.s0.zarr
ln -s $OUT_STITCH/stitched-mesh.s0.zarr $OUT_ALIGN/stitched-mesh.s0.zarr
ln -s $OUT_STITCH/stitched-invmap.s0.zarr $OUT_ALIGN/stitched-invmap.s0.zarr
ln -s $OUT_STITCH/stitched-invmap-box.s0.zarr $OUT_ALIGN/stitched-invmap-box.s0.zarr

./N-planes-align.sh "data-aphid-N-planes" $OUT_ALIGN 1280 19380 256,128,64 64,32,16 1,2 0.01 0.1 256 128 64 64
```

`N-planes-align.sh` writes `warped.$PARAMS.zarr` into `$OUT_ALIGN`, and its last two jobs build `$OUT_ALIGN/multiscale.$PARAMS.zarr/s1..s4` and then move `warped.$PARAMS.zarr` to `$OUT_ALIGN/multiscale.$PARAMS.zarr/s0`; the regenerated `s0` is therefore at `$OUT_ALIGN/multiscale.$PARAMS.zarr/s0` once all jobs are done.

With Step 1 done as in Section **3**, this standard Step 2 reproduces the original `flow`, `mesh`, `invmap`, and warped volume for all of `z = 1280 .. 19379` (Section **5A**); no further correction step is needed.

**Parameters:**
- `data_loader = "data-aphid-N-planes"`
- `minz = 1280`, `maxz = 19380` (`midz = (19380 - 1280)/2 + 1280 = 10330`, where `mesh[:, 10330, :, :] == 0`)
- `patch_size = 256,128,64` (3-pass pre-targeted coarse-to-fine optical flow)
- `stride = 64,32,16` (finest stride `16` at `s_min = 1` $\implies$ `stride_scale_min = 32` px at `s0`)
- `scales = 1,2` (2x and 4x downsampled; formatted in filenames as `scales12`)
- `k0 = 0.01`, `k = 0.1`
- `batch_size = 256`
- `chunkxy = 128`, `chunkz = 64`, `nslices = 64`
- **Resin masking:** None.

*(Historical boundary note: in the original March 2026 run, the March 17 edge-chunk bugfix re-warp at commit `3fe56cf` was invoked with `maxz = 19379` in-place over the March 14 `maxz = 19380` warp, so `z = 1280..19379` reflect `3fe56cf` while the final slice `z = 19380` in Z-chunk `302` retained the March 14 `197831c` warp, which left chunks on the lower and right edges unwritten. In the surviving volume that slice is therefore zero for `y >= 16384` (slice `19379` has data down to `y = 16479`) and in a stepped block at the lower right (from `x >= 20480` for `y >= 12288` to `x >= 18432` for `y >= 16128`): `5.3` million voxels, `1.5%` of the plane, in `383` chunks. Outside those chunks the slice equals what the current code produces (`112` chunks sampled). `flow`, `mesh`, and `invmap` cover `1280..19380` identically.)*

### 4B. Reference Re-Anchoring of `z = 1280 .. 5597` — Superseded and Removed
Earlier versions of this document followed Section 4 with `./N-planes-reanchor-mesh.sh`, which re-fitted `mesh.$PARAMS.zarr` and `invmap.$PARAMS.zarr` for `z = 1280 .. 5597` against the reference volume. That was a workaround for the 14 Step 1 planes that had not yet been reproduced (**3D**), and it gave approximate transforms (about `0.06 px` median Step 2 error, with patches several pixels off on some slices).

It is no longer needed: with Step 1 done as in Section **3**, the `mesh` and `invmap` that `N-planes-align.sh` writes are the original ones for every slice. The re-anchored `mesh` / `invmap` planes that were in `aphid/final3` were replaced with the exact ones on 2026-12-04, and `N-planes-reanchor-mesh.sh`, `N-planes-reanchor-mesh.py`, and `N-planes-scan-impulses.py` were removed from the branch (they are last present at commit `6d9682a`).

### Step 2 Outputs Written to `$OUT_ALIGN`
1. `flow.patch256,128,64.stride64,32,16.scales12.k00.01.k0.1.zarr` (`float64`, `[2, 19381, 516, 661]`)
2. `mesh.patch256,128,64.stride64,32,16.scales12.k00.01.k0.1.zarr` (`float64`, `[2, 19381, 516, 661]`)
3. `invmap.patch256,128,64.stride64,32,16.scales12.k00.01.k0.1.zarr` (`float64`, `[2, 19381, 516, 661]`)
4. `multiscale.patch256,128,64.stride64,32,16.scales12.k00.01.k0.1.zarr` (`s0`..`s4`, `uint8`, chunks `[64, 128, 128]`, isotropic `2x2x2` mean downsampling)

---

## 5. Verification & Point Reverse-Mapping (Julia)

### 5A. Verify Zarr Byte-Identity (`verify-zarr.jl`)
Compares `.zarray` metadata, compressed Zstd chunk files on disk, and decompressed `UInt8` voxel values in parallel (`Threads.@threads`):

```zsh
# reference (original) first, regenerated candidate second:
~/.juliaup/bin/julia +1.12 --project=. -t auto ./verify-zarr.jl \
    $REF/multiscale.$PARAMS.zarr/s0 \
    $OUT_ALIGN/multiscale.$PARAMS.zarr/s0 \
    --z-chunks $(echo {20..87} 122 146 161 249 250 251 302 | tr ' ' ,) --z-range 1280,19379
```

Z-chunks `20 .. 87` are the whole lower stack (`z = 1280 .. 5631`) and the other seven sample the upper stack; together they are the set that was checked for this document (about `1.44` million chunk files, `1 TB` on each side). Leaving out `--z-chunks` compares every chunk of the volume. If the final `multiscale` / `mv` jobs of `N-planes-align.sh` have not run yet, the candidate is still at `$OUT_ALIGN/warped.$PARAMS.zarr`. Run it on a multi-core compute node (e.g. `bsub -Pcellmap -n 16`).

**How the checks behind this document were run:**
- *Upper stack (Nov 2026).* A full run of Sections **3**–**4**. The 7 diagnostic Z-chunks `122, 146, 161, 249, 250, 251, 302` were compared with `--z-range 5598,19379`: `142,096 / 142,479` compressed chunk files byte-identical; the other `383` are the chunk files of Z-chunk `302` on its lower and right edges (Y-chunk index `128`, and Y-chunk indices `96..127` at the right edge, e.g. `302/100/160`), which decompress to `voxel_mismatches = 0`, `max_abs_diff = 0` within the range and differ only on `z = 19380` (boundary note in Section **4**), so `verify-zarr.jl` reports `PASS (compressed_byte_identical=false)` for that Z-chunk. Separately, `2,400` random `128 × 128` chunks on `393` random slices outside those Z-chunks were re-warped with `warp.jl`: `0` mismatches in `39.3` million voxels.
- *Lower stack (2026-12-04).* After the 14 planes of **3D** were corrected, `N-planes-flow.py` was re-run for the 11 64-slice slabs containing them (28 pairs touch a corrected plane; the other 676 recomputed pairs came out byte-identical to the existing ones), the mesh relaxation of `N-planes-mesh.py` was re-run from `z = 5598` down to `1280` starting from the existing `mesh[5598]`, `N-planes-invmap.py` re-inverted it, and Z-chunks `20 .. 87` were re-warped with `N-planes-warp.jl`. Result against the reference: `1,299,261 / 1,299,261` compressed chunk files (`957 GB`) byte-identical, `VERIFICATION RESULT: PASS (compressed_byte_identical=true)`. No information from the reference volume enters that computation.
- *Every slice.* Starfish (the file-system index at `starfish.int.janelia.org`) still had the file sizes of the deleted original intermediates as of 2026-03-17. All `18,101` regenerated stitched planes match the originals' chunk sizes, and the `flow`, `mesh`, and `invmap` planes (one compressed file per slice, `18,100` each) have exactly the originals' sizes. A plane that really differs changes nearly all of its chunk sizes, so this rules out a wrong Step 1 plane or Step 2 transform anywhere in `z = 1280 .. 19380`.

### 5B. Reverse-Map Points from Aligned Zarr to Raw Tiles (`reverse-map.jl`)
Maps 0-based Neuroglancer coordinates `x,y,z` at any pyramid level (`--level 0..4`) through Step 2 (`invmap.*.zarr`, using the exact `BSpline(Linear())` + `sx, sy` convention from `warp.jl`) and Step 1 (`stitched-invmap.s0.zarr` + `stitched-invmap-box.s0.zarr`, respecting painter's order and tile margins) back to `(tile_id, x_raw, y_raw)` in the raw MultiSEM HDF5 tile. The example queries the published transforms in `/nrs/cellmap/arthurb/aphid/final3` and `/nrs/cellmap/arthurb/aphid/final`; to query a fresh regeneration instead, pass `--align-basepath $OUT_ALIGN --stitch-basepath $OUT_STITCH`:

```zsh
~/.juliaup/bin/julia +1.12 --project=. ./reverse-map.jl \
    --align-basepath /nrs/cellmap/arthurb/aphid/final3 \
    --stitch-basepath /nrs/cellmap/arthurb/aphid/final \
    --level 0 \
    10000,4000,10330
```

`reverse-map.jl` prints one JSON record per point. A point that lands on the stitched canvas but on no tile gets `"raw_tile": null`, and a point outside the region covered by its slice's Step 2 inverse map (e.g. `21120,16490,5000`, or any point past the canvas edge) gets both `"stitched_s0_xy": null` and `"raw_tile": null`; the other points on the command line are still mapped. One limit to know about: right at a tile seam a small fraction of pixels are attributed to the neighbouring tile instead of the one they were rendered from (in seam regions of 7 slices, `389` of `333,504` overlap pixels whose source tile could be told from the image, `0.12%`; the returned coordinates are then a valid position in that neighbour).

#### Spatial Accuracy of the Reverse Mapping (`s0` pixels, `8 nm/px`)
Measured on 2026-12-04, with the exact transforms in place. For each `128 × 128` patch (`6` tile interiors + `3` tile-seam probes per slice) every pixel is mapped back with the equations of `reverse-map.jl`, the source image is Lanczos-4-sampled at the mapped coordinates, and one sub-pixel shift between that and the reference voxels is estimated by phase correlation (resolution `0.02 px`). "Step 2" samples `stitched.s0.zarr`; "End-to-End" samples the raw MultiSEM HDF5 `mipmap.0` tiles. No patch was excluded.

| Z-Slice Regime | Step 2 (`REF <-> stitched.s0`) Median / P95 / Max | End-to-End (`REF <-> Raw HDF5`) Median / P95 / Max |
| :--- | :--- | :--- |
| **`z = 5598 .. 19379`** (`15` slices, `135` patches) | `0.0000` / `0.0000` / `0.0000 px` | `0.0200` / `0.1020` / `0.1414 px` |
| **`z = 1280 .. 5597`** (`42` slices, `378` patches) | `0.0000` / `0.0000` / `0.0000 px` | `0.0200` / `0.0447` / `0.1217 px` |

The lower-stack slices include 13 of the 14 planes of **3D** and the slices that earlier versions of this document reported as up to `9.5 px` off (`z = 2109`, `2111`); the 14th plane, `z = 4525`, was measured separately with the same result (Step 2 `0.0000 px` on all 9 patches, end-to-end at most `0.057 px`). The end-to-end residual is the limit of the measurement rather than a mapping error: the reference voxels were resampled twice with `uint8` rounding in between (raw tile → stitched plane → aligned volume), while the comparison resamples the raw tile once.

### 5C. Minimal Files Needed to Reverse the Transforms
To reverse-map coordinates from the aligned multiscale Zarr back to raw MultiSEM tiles, **you only need to retain the `*invmap*` Zarr directories—nothing else from intermediate stages is required**:
1. Step 2 (`$OUT_ALIGN`; published copy in `/nrs/cellmap/arthurb/aphid/final3`): `invmap.patch256,128,64.stride64,32,16.scales12.k00.01.k0.1.zarr`
2. Step 1 (`$OUT_STITCH`; published copy in `/nrs/cellmap/arthurb/aphid/final`): `stitched-invmap.s0.zarr` and `stitched-invmap-box.s0.zarr`

Intermediate arrays such as `stitched.s0.zarr`, `stitched-mesh.s0.zarr`, `flow.*.zarr`, and `mesh.*.zarr` are **not** needed to invert coordinates once alignment and verification are complete. (`reverse-map.jl` takes the Step 2 grid from the dimensions of `invmap.*.zarr` itself; it was run with only the three arrays above present.)

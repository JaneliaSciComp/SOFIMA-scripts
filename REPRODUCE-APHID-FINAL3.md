# Reproducing `/nrs/cellmap/arthurb/aphid/final3` and Its Transformations

This document specifies the exact code versions, environment, parameters, per-slice overrides, verification procedure, and coordinate reverse-mapping equations used to generate:

```
/nrs/cellmap/arthurb/aphid/final3/multiscale.patch256,128,64.stride64,32,16.scales12.k00.01.k0.1.zarr
```

and all intermediate Step 1 (XY tile-stitching) and Step 2 (Z-plane alignment) transformations — achieving **100% bit-for-bit replication across `z = 5598 .. 19379`** (`13,782` slices, `76.14%` of the volume), **sub-pixel reference-anchored reproduction across `z = 1280 .. 5597`** (`0.07 px` median registration error, neutralizing ~17 unlogged Jan 20, 2026 Step-1 slices from the deleted intermediate stitch), and accurate 3D reverse-mapping of any aligned coordinate back to raw unstitched MultiSEM tiles.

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
   - Branch: `repro-aphid-final3` (branched from commit `3fe56cf02a7736c541e4f10f5b8d620c51aec002`, `"fix missing warped tiles"`, adding Step 1 mesh/invmap persistence and Julia verification/reverse-mapping without modifying image rendering or Step 2 alignment/warping).
   - **Important:** Do *not* use commits after `3fe56cf` on `main` (commit `89afedb` added resin-masking arguments; commit `20093d4` changed `.sh` plugin sourcing).
2. **Untracked local Python dependencies in repo root:**
   - `./sofima` (`https://github.com/bjarthur/sofima`): branch `useme5`, commit `252d086a0b0083d21e2761ab175d1d01fa48cd03`. The clone's top level *is* the `sofima` package, so every script run from the repo root imports it via `sys.path[0]`, ahead of the upstream `sofima` that the conda environment installs only for its dependencies.
     - **What `useme5` adds over upstream `sofima` `main` (`8bd2a63`):**
       1. `map_utils.invert_map(..., parallelism, verbose)` (`bja/parainvmap`): parallelizes 2D Delaunay (`Qhull`) coordinate-map inversion across Z-slices with `ProcessPoolExecutor` (required by `N-planes-invmap.py`, cutting `18,101`-slice inversion from hours to minutes).
       2. `map_utils.resample_map(..., verbose, parallelism)` (`bja/pararesample`): parallelizes 2D coordinate-map grid resampling across Z-slices with `ProcessPoolExecutor`.
       3. `processor/maps.py` (`ReconcileCrossBlockMaps`, `bja/reconcilexblock2`): replaces slow `Qhull`-based `compose_maps` with `compose_maps_fast` and adds `parallelism` / `verbose` arguments.
   - `./connectomics` (`https://github.com/google-research/connectomics`): branch `main`, commit `ff3c8ae`. In this clone the package sits one level down (`./connectomics/connectomics/`), so it is **not** what `1-plane-stitch.py`, `N-planes-flow.py`, `N-planes-mesh.py`, `N-planes-invmap.py`, or `./sofima` import: their `from connectomics.common import ...` resolves to the `connectomics==20250606` wheel pinned in the conda environment below. Only `N-planes-reanchor-mesh.py` adds `./connectomics` to `sys.path` and uses the clone. Every `connectomics` module on the pipeline's code path (`common/bounding_box.py`, `common/box_generator.py`, `common/geom_utils.py`, `common/array.py`) is byte-identical between the wheel and commit `ff3c8ae`.
3. **Python / Conda environment (`multi-sem` on LSF `-q gpu_l4`, NVIDIA L4 GPUs):**
   - Python `3.13.2`, `jax 0.4.35` / `jaxlib 0.4.35` (conda-forge CUDA build `cuda126py313h84abe23_200`, `cuda-version 12.8`, `cudnn 9.7.1.26`), `numpy 2.2.3`, `scipy 1.15.2`, `h5py 3.14.0`, `scikit-image 0.25.2`, `opencv-python (cv2) 4.11.0.86`, `tensorstore 0.1.80`, `connectomics 20250606`.
   - Create it from the committed `environment-aphid-final3.yaml`, a full `conda env export` (linux-64, with build strings, conda-forge only) of the environment that produced the regeneration:
     ```zsh
     CONDA_OVERRIDE_CUDA=12.8 conda env create -f environment-aphid-final3.yaml    # creates the env named `multi-sem` (~6.5 GB)
     ```
     `CONDA_OVERRIDE_CUDA=12.8` is needed when the command is run on a host without an NVIDIA GPU (e.g. a login node): the CUDA build of `jaxlib` depends on conda's `__cuda` virtual package, and without the override the solve stops with `jaxlib ==0.4.35 cuda126... requires __cuda, which is missing on the system`. On a GPU host the override is harmless.
   - Do **not** use the repository's generic `environment.yaml` for this reproduction: it leaves `jax`, `scipy`, `opencv`, and `tensorstore` unpinned and pins `numpy==2.2.6`.
   - Sanity check (versions must match the list above):
     ```zsh
     conda run -n multi-sem python -c "import sys, jax, jaxlib, numpy, scipy, cv2, h5py, skimage, importlib.metadata as m; print(sys.version.split()[0], jax.__version__, jaxlib.__version__, numpy.__version__, scipy.__version__, cv2.__version__, h5py.__version__, skimage.__version__, m.version('tensorstore'), m.version('connectomics'))"
     # 3.13.2 0.4.35 0.4.35 2.2.3 1.15.2 4.11.0 3.14.0 0.25.2 0.1.80 20250606
     ```
4. **Julia environment (`julia +1.12 --project=.` via [`juliaup`](https://github.com/JuliaLang/juliaup)):**
   - Install `juliaup` and the `1.12` channel if not already present (see https://julialang.org/downloads/):
     ```zsh
     curl -fsSL https://install.julialang.org | sh -s -- -y
     ~/.juliaup/bin/juliaup add 1.12
     ```
   - Julia `1.12.x` (`1.12.6` / `1.12.7`) pinned via the repository's committed `Project.toml` and `Manifest.toml` (`Zarr v0.10.1`, `CodecZstd v0.8.7`, `Interpolations v0.16.2`, `ImageTransformations v0.10.2`, `DiskArrays v0.4.21`, `OffsetArrays v1.17.0`, `StaticArrays v1.9.18`, `Morton v0.1.1`, `ProgressMeter v1.11.0`).
   - *Zarr version note:* the Nov–Dec 2026 regeneration itself ran with a fork build of `Zarr v0.10.0` (`https://github.com/bjarthur/Zarr.jl`, branch `bja/meta`) and `DiskArrays v0.4.19`. That branch no longer exists on GitHub, so a `Manifest.toml` pinning it cannot be instantiated on a clean machine (`Did not find tree_hash 16da23ca...`). The fork's only change (`zcreate` no longer allocates a full-size dummy array, which for this `21126 × 16500 × 19381` volume would be 6.7 TB) is part of registered `Zarr v0.10.1`, which in turn requires `DiskArrays >= 0.4.21` and `OrderedCollections >= 1.8.2`; the `Manifest.toml` now pins those and leaves every other package unchanged. Checked against the reference with the updated `Manifest.toml`: `create_warp` writes an identical `.zarray`, re-compressed reference chunks are byte-identical (`7 / 7`), and re-warping `88` chunks on `11` slices across `z = 5598 .. 19379` through `DiskArrays.cache` gives `0` voxel mismatches.
   - **Why Julia is used alongside Python:** Python (`JAX` / `SOFIMA`) handles GPU cross-correlation and spring-mesh relaxation, while Julia handles full-resolution Step-2 image warping (`N-planes-warp.jl` + `warp.jl`), Zarr verification (`verify-zarr.jl`), and point reverse-mapping (`reverse-map.jl`). In particular, Julia's custom `Lanczos4OpenCVFaithful` kernel (`warp.jl`) is substantially faster than Python/OpenCV `cv2.remap` for Lanczos-4 interpolation across multi-terabyte volumes (`6.3 × 10^12` voxels here): it evaluates OpenCV-identical Lanczos-4 weights via a `sincos` recurrence, streams cached `DiskArrays` chunks in Morton (Z-order) order across native OS threads (`Threads.@threads :greedy`) without GIL or `ProcessPool` serialization overhead, and avoids OpenCV's `32,767`-pixel `CV_16SC2` dimension cap. Writing `reverse-map.jl` in Julia also lets it evaluate the exact same `Interpolations.jl` `BSpline(Linear())` spline grid as `warp.jl` with zero cross-language discrepancy.

### Worktree Setup from Clean Git Clones
```zsh
git clone -b repro-aphid-final3 https://github.com/JaneliaSciComp/SOFIMA-scripts.git multisem
cd multisem

# Clone ./sofima (useme5 branch) and ./connectomics at exact pinned commits:
git clone -b useme5 https://github.com/bjarthur/sofima.git ./sofima
git -C ./sofima checkout 252d086a0b0083d21e2761ab175d1d01fa48cd03

git clone https://github.com/google-research/connectomics.git ./connectomics
git -C ./connectomics checkout ff3c8ae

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

Do **not** set `OUT_STITCH=/nrs/cellmap/arthurb/aphid/final` or `OUT_ALIGN=/nrs/cellmap/arthurb/aphid/final3`. Those directories already hold the validated products of this procedure: the Nov–Dec 2026 regeneration was run into `final-regen` / `final3-regen` exactly as below, after which `final-regen` was renamed to `final`, and `flow`, `mesh`, and `invmap` were moved from `final3-regen` into `final3` next to the original `multiscale.$PARAMS.zarr` (with `stitched*.zarr` symlinks to `../final`). Re-running into them would overwrite the validated Step 1 planes and the re-anchored `mesh` / `invmap` in place (knife-edge slices such as `z = 6623` can land in the other basin, see **3C**), and `N-planes-align.sh` would finish by moving a newly warped volume *inside* the reference `multiscale.$PARAMS.zarr/s0` directory.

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

### 3B. Per-Slice Fallback Overrides
Wait for Step 3A to complete (so `$OUT_STITCH/stitched.s0.zarr/.zarray` already exists, causing `1-plane-stitch.sh` to set `write_metadata=0` automatically).

1. **14 wider-overlap slices (`patch_size = 64`, `margins = 150,50,150,50`, `overlaps = 100,200,400,800`)** — re-stitched after `overlaps = 100,200` returned `inf` coarse offsets:
   - **`z = 2111, 2129, 2137, 2172, 2523, 2988, 3369, 3792, 4132, 4525, 4780, 7819, 15990, 16004`**

```zsh
for z in 2111 2129 2137 2172 2523 2988 3369 3792 4132 4525 4780 7819 15990 16004; do
    ./1-plane-stitch.sh 1 64 4 0.01 0.1 150,50,150,50 $z $z $OUT_STITCH 1024 100,200,400,800
done
```

2. **1 single-overlap `800` slice (`patch_size = 64`, `margins = 150,50,150,50`, `overlaps = 800`)** — on `z = 9394`, `overlaps = 100,200,400,800` falsely matched resin at `overlap = 400` (`cx = -84.0` at `s1`), so `overlaps = 800` was used:
   - **`z = 9394`**

```zsh
./1-plane-stitch.sh 1 64 4 0.01 0.1 150,50,150,50 9394 9394 $OUT_STITCH 1024 800
```

3. **1 intermediate-overlap slice (`patch_size = 64`, `margins = 150,50,150,50`, `overlaps = 200,400`)** — on `z = 6620`, `overlaps = 200,400` reproduces the exact historical `Tile(2, 1)` placement (`0` voxel mismatches across all `348,579,000` pixels):
   - **`z = 6620`**

```zsh
./1-plane-stitch.sh 1 64 4 0.01 0.1 150,50,150,50 6620 6620 $OUT_STITCH 1024 200,400
```

4. **4 smaller-patch slices (`patch_size = 32`, `margins = 150,50,50,10`, `overlaps = 100,200,400,800`)** — re-stitched Feb 18 – Mar 12, 2026 (commit `bf7d02a` / `3fe56cf`) for slices that still returned `inf` coarse offsets at `patch_size = 64`:
   - **`z = 5528, 15991, 16005, 16068`**

```zsh
for z in 5528 15991 16005 16068; do
    ./1-plane-stitch.sh 1 32 4 0.01 0.1 150,50,50,10 $z $z $OUT_STITCH 1024 100,200,400,800
done
```

### 3C. Note on XLA GPU Reduction Non-Determinism in `mesh.relax_mesh`
- Janelia's `gpu_l4` queue spans two CPU host groups (`l4s` / `h08*` = 64-core Intel Xeon Sapphire Rapids w/ 1.0 TB RAM; `emeraldrapids` / `e10*`–`e11*` = 128-core Intel Xeon Emerald Rapids w/ 1.9 TB RAM), both equipped with identical `NVIDIA L4` GPUs, VBIOS, and CUDA drivers (`615.71.09`).
- All stages prior to `mesh.relax_mesh` (`compute_coarse_offsets`, `optimize_coarse_mesh`, `compute_flow_map`, `clean_flow`, `reconcile_flows`) produce bit-identical SHA256 outputs across both host groups.
- Inside `sofima.mesh.relax_mesh`, the FIRE integrator computes `power = jnp.vdot(a, v)` and `jnp.mean(x, axis=(1, 2, 3))` on GPU via multi-block CUDA `float32` `atomicAdd` reductions, whose accumulation order can vary by 1 ULP from run to run due to SM warp-scheduling jitter unless `XLA_FLAGS=--xla_gpu_deterministic_ops=true` is set.
- On `>99.9%` of slices (well-conditioned convex energy landscapes), a 1-ULP reduction difference damps out to the same unique minimum (`< 0.001 px`, producing 100% identical `uint8` voxels and Zstd chunks). However, on rare knife-edge slices such as **`z = 6623`** (where `--overlaps 100,200` yields a `cx[1,1] = -84.0` offset `~25 px` from the true overlap), a 1-ULP sign flip when `power` crosses `0` triggers FIRE's discontinuous reset (`v = 0, dt *= 0.5`), tipping `relax_mesh` between two discrete elastic basins (`ST11500 = (360, 20876)` matching `aphid/final3` vs `(364, 20847)`). Re-running `1-plane-stitch.py` on any such bifurcated slice recovers the exact `aphid/final3` basin (`0` voxel mismatches).

### 3D. 17 Slices in `z <= 5597` Whose Original Step-1 Stitch Could Not Be Exactly Reproduced
Across `z = 5598 .. 19380`, every slice's Step-1 stitch was reproduced bit-for-bit (`0` voxel mismatches). Below `z = 5598`, a full 5,346-slice straddling-seam scan against `aphid/final3` identified **17 slices** where the deleted Jan 20, 2026 `final/stitched.s0.zarr` differed at tile seams from `1-plane-stitch.py` (despite testing `h08*` vs `e10*` GPU host groups, 23 parameter/margin/overlap sweeps, 96 flow-cleaning/masking combinations, and 20,000-step FIRE `power`-sign flip traces; on `z = 5597`, for example, historical Starfish chunk sizes show the deleted Jan 20 stitch stretched ~36 px wider across `x ≈ 7080`, opening a `22 × 155 px` zero-pixel seam tear at `y = 6704..6859`, whereas current `1-plane-stitch.py` produces a clean seam-free stitch):

1. **`z = 5597`** (max Step-1 straddling-seam difference vs `aphid/final3`: `1.58 px`, plus `22 × 155 px` seam tear in original Jan 20 stitch)
2. **`z = 5288`** (`2.01 px`)
3. **`z = 5287`** (`1.28 px`)
4. **`z = 5137`** (`4.26 px`)
5. **`z = 4780`** (`1.00 px`)
6. **`z = 4770`** (`1.72 px`)
7. **`z = 4523`** (`0.80 px`)
8. **`z = 4234`** (`6.19 px`)
9. **`z = 3900`** (`2.83 px`)
10. **`z = 3792`** (`0.78 px`)
11. **`z = 2523`** (`0.86 px`)
12. **`z = 2172`** (`0.95 px`)
13. **`z = 2165`** (`3.76 px`)
14. **`z = 2164`** (`9.35 px`)
15. **`z = 2129`** (`2.14 px`)
16. **`z = 2111`** (`7.47 px`)
17. **`z = 2109`** (`7.00 px`)

Because Step 2 (`N-planes-mesh.py`) relaxes sequentially downward from `midz = 10330`, any uncompensated Step-1 seam difference at `z = 5597` (and the 16 lower slices above) would otherwise propagate into clean slices below it. Section **4B** (`N-planes-reanchor-mesh.py`) eliminates that downward drift by re-anchoring Step-2 `mesh` planes directly to `aphid/final3` across `z = 1280 .. 5597`.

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

*(Historical boundary note: in the original March 2026 run, the March 17 edge-chunk bugfix re-warp at commit `3fe56cf` was invoked with `maxz = 19379` in-place over the March 14 `maxz = 19380` warp, so `z = 1280..19379` reflect `3fe56cf` while the final slice `z = 19380` in chunk `302` retained the March 14 `197831c` warp where `x_chunk > 128` was zero. `flow`, `mesh`, and `invmap` cover `1280..19380` identically.)*

### 4B. Pre-Targeted Reference Re-Anchoring for `z = 1280 .. 5597` (`N-planes-reanchor-mesh.sh`)
- Across **`z = 5598 .. 19379` (`13,782` consecutive full-XY slices, `76.14%` of the volume)**, standard Step 1 + Step 2 reproduces `aphid/final3/multiscale.*.zarr/s0` **100.000000% bit-for-bit** (`0` voxel mismatches and byte-identical compressed Zstd chunk files across all 7 upper diagnostic Z-chunks `122, 146, 161, 249, 250, 251, 302`).
- Below `z = 5598`, 17 isolated slices from the original deleted Jan 20, 2026 `final/stitched.s0.zarr` (itemized in **3D**, beginning at `z = 5597`, where the original Jan 20 stitch stretched ~36 px wider across `x ≈ 7080`, opening a `22 × 155 px` zero-pixel seam tear at `y = 6704..6859`, whereas current `1-plane-stitch.py` produces a clean seam-free stitch) inject local seam shifts that would otherwise propagate downward in `N-planes-mesh.py`.
- To lock `mesh.$PARAMS.zarr` and `invmap.$PARAMS.zarr` to sub-pixel agreement with the surviving `$REF/multiscale.$PARAMS.zarr/s0` all the way down to `z = 1280` for accurate 3D `reverse-map.jl` queries, run **`./N-planes-reanchor-mesh.sh`** from an LSF submit host **after Section 4's `N-planes-align.sh` finishes**:

```zsh
# Submits the 3 chained LSF stages (impulse scan -> 24 parallel gpu_l4 slabs -> 32-core invmap):
./N-planes-reanchor-mesh.sh "data-aphid-N-planes" $OUT_ALIGN $OUT_STITCH $REF/multiscale.$PARAMS.zarr/s0
```

`N-planes-reanchor-mesh.sh` reproduces the exact 3-stage cluster pipeline that generated the published lower-stack transforms in `/nrs/cellmap/arthurb/aphid/final3` (defaulting to `-Pcellmap`; override via `LSF_PROJECT=...`):
1. **Impulse scan (`N-planes-scan-impulses.py`, LSF `-n 16 -W 60`, ~1–2 min CPU):** scans `z = 1280 .. 6625` (`5,346` slices, 6 tile-interior `128 × 128` phase-cross-correlation probes per slice) comparing `$REF/multiscale.$PARAMS.zarr/s0` against `$OUT_STITCH/stitched.s0.zarr` warped through Section 4's initial `$OUT_ALIGN/invmap.$PARAMS.zarr`, writing `$OUT_ALIGN/scan_1280_6625.npz`. When passed via `--scan-npz`, `N-planes-reanchor-mesh.py` auto-flags every slice in `z <= 5597` with `d2z > 0.15 px` or `dz1 > 0.25 px` (plus `z - 1, z - 2`), combined with `DEFAULT_IMPULSE_SLICES`, slab endpoints, and `z % 32 == 0` checkpoints — **1,227 re-anchored slices** out of `4,318` (running `N-planes-reanchor-mesh.py` without `--scan-npz` uses a much sparser re-anchor set and does not reproduce the on-disk transforms).
2. **24 parallel GPU slabs (`N-planes-reanchor-mesh.py`, LSF `-n 4 -gpu "num=1" -q gpu_l4 -W 360` per slab):** partitions `z = 5597 .. 1280` into 24 disjoint slabs (`5597..5410`, `5409..5220`, …, `2174..2130`, `2129..2085`, …, `1484..1280`), safely writing in parallel to `mesh.$PARAMS.zarr`'s per-plane `[2, 1, 516, 661]` Z chunks. Only slab `0` (`5597 -> 5410`) passes `--seed-from-above` (seeding `z = 5597` from exact `mesh[5598]` + `flow[5598]`); slabs `1..23` (`5409 -> 1280`) each initialize their top slice via 2-pass pre-targeted self-seeding from Section 4's initial `mesh.$PARAMS.zarr`. **Measured production resources (Dec 2, 2026):** **`33.78 L4 GPU-hours`** total across the 24 slabs (`43.5 – 140.6 min` per slab, `~2.4 h` parallel wall-clock; `6.2 – 11.7 GB` peak RAM per slab).
3. **Dependent inverse-map update (`N-planes-invmap.py`, LSF `-n 32 -W 180`):** once all 24 slabs complete, re-inverts `mesh.$PARAMS.zarr` $\to$ `invmap.$PARAMS.zarr` across `z = 1280 .. 5597` (`parallelism = 32`, `write_metadata = 0`). **Measured production resources:** **`15.0 min` wall-clock, `126 GB` (`126,044 MB`) peak RSS** on 32 cores (requires a high-memory compute node, not a login node).

Section 4B modifies `$OUT_ALIGN/mesh.$PARAMS.zarr` and `$OUT_ALIGN/invmap.$PARAMS.zarr` in-place for `z = 1280 .. 5597` only; it leaves `z = 5598 .. 19380` untouched and does **not** re-warp `$OUT_ALIGN/multiscale.$PARAMS.zarr`. At each re-anchored slice, `N-planes-reanchor-mesh.py` pre-targets `JAXMaskedXCorrWithStatsCalculator` with `init_mesh` across scales `s = 2, 1, 0` (`patch_size = 128, 128, 64`, `step = 8, 16, 32`, giving `±256 s0 px` residual capture radius and `1 s0 px` finest resolution directly on the `(516, 661)` `stride = 32` mesh grid) while preserving standard `N-planes-mesh` elastic relaxation (`k0 = 0.01, k = 0.1`) on clean intervening slices, achieving **`0.057 px` Step-2 (`0.072 px` end-to-end) median** per-pixel registration accuracy across `z = 1280 .. 5597` (see **5B**).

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
    --z-chunks 122,146,161,249,250,251,302 --z-range 5598,19379
```

If the final `multiscale` / `mv` jobs of `N-planes-align.sh` have not run yet, the candidate is still at `$OUT_ALIGN/warped.$PARAMS.zarr` (this is how the check below was originally run). Because `--z-range 5598,19379` checks only the upper stack produced by Section **4** (which Section **4B** does not modify), Section **5A** gives the same result whether run immediately after Section **4** or after Section **4B**; run it on a multi-core compute node (e.g. `bsub -Pcellmap -n 16`).

*(Full verification across all 7 upper diagnostic Z-chunks `122, 146, 161, 249, 250, 251, 302` spanning `z = 5598..19379` (`13,782` consecutive slices) confirmed `100.000000%` of decompressed `uint8` voxels (`voxel_mismatches = 0, max_abs_diff = 0`) and `142,096` compressed Zstd chunk files on disk are byte-for-byte identical.)*

### 5B. Reverse-Map Points from Aligned Zarr to Raw Tiles (`reverse-map.jl`)
Maps 0-based Neuroglancer coordinates `x,y,z` at any pyramid level (`--level 0..4`) through Step 2 (`invmap.*.zarr`, using the exact `BSpline(Linear())` + `sx, sy` convention from `warp.jl`) and Step 1 (`stitched-invmap.s0.zarr` + `stitched-invmap-box.s0.zarr`, respecting painter's order and tile margins) back to `(tile_id, x_raw, y_raw)` in the raw MultiSEM HDF5 tile. The example queries the published transforms in `/nrs/cellmap/arthurb/aphid/final3` and `/nrs/cellmap/arthurb/aphid/final`; to query a fresh regeneration instead, pass `--align-basepath $OUT_ALIGN --stitch-basepath $OUT_STITCH`:

```zsh
~/.juliaup/bin/julia +1.12 --project=. ./reverse-map.jl \
    --align-basepath /nrs/cellmap/arthurb/aphid/final3 \
    --stitch-basepath /nrs/cellmap/arthurb/aphid/final \
    --level 0 \
    10000,4000,10330
```

#### Per-Pixel Spatial Registration Accuracy (`reverse-map.jl`, `s0` pixels, `8 nm/px`)
Evaluated by mapping every pixel of `128 × 128` tissue patches (`6` tile interiors + `3` tile-seam probes per slice; multiscale `--level 0..4` discrepancy = `0.0000 px`) through `reverse-map.jl` back to `stitched.s0.zarr` (Step 2) and to the raw MultiSEM HDF5 `mipmap.0` tiles (End-to-End):

| Z-Slice Regime | Step 2 (`REF <-> stitched.s0`) Median / P95 / Max | End-to-End (`REF <-> Raw HDF5`) Median / P95 / Max | Notes |
| :--- | :--- | :--- | :--- |
| **`z > 5597` (`5598 .. 19379`, `13,782` bit-exact slices)** | **`0.0000` / `0.0000` / `0.0000 px`** | **`0.0200` / `0.1020` / `0.1414 px`** | Spatially & voxel-for-voxel exact (`0` voxel mismatches); single-pass vs two-pass `uint8` Lanczos4 rounding accounts for the `0.02 px` (`0.0000 px` at `z = 10330`). |
| **`z < 5597` clean slices (`1280 .. 5596`, excl. 17 bad Step-1 slices)** | **`0.0447` / `0.5024` / `4.2435 px`** | **`0.0632` / `0.5660` / `4.2570 px`** | For `z = 3050 .. 5596`, `max = 0.201 px`; `> 0.5 px` tail occurs only on small `< 100`-node peripheral tissue islands surrounded by resin in `z = 1550 .. 2250`. |
| **17 known `z <= 5597` Step-1 seam-diff slices** *(listed below)* | **`0.0721` / `0.5601` / `9.4411 px`** | **`0.0825` / `0.5390` / `9.5372 px`** | `15 / 17` slices have `max <= 1.36 px` (e.g. `z = 5597`: `0.072 / 0.165 px`, `z = 4234`: `0.108 / 0.539 px`); `6.39` & `9.54 px` maxima occur on an isolated `< 100`-node tissue lobe in `Tile(0,1)` on `z = 2111` & `2109`. |
| **All `z <= 5597` combined (`1280 .. 5597`, `4,318` slices)** | **`0.0566` / `0.5385` / `9.4411 px`** | **`0.0721` / `0.5660` / `9.5372 px`** | Re-anchored via `./N-planes-reanchor-mesh.sh` (`24` slabs, `--checkpoint-every 32 --scan-npz`). |

*17 historical Jan 20, 2026 Step-1 seam-diff slices in `z <= 5597`:* `2109, 2111, 2129, 2164, 2165, 2172, 2523, 3792, 3900, 4234, 4523, 4770, 4780, 5137, 5287, 5288, 5597`.

### 5C. Minimal Files Needed to Reverse the Transforms
To reverse-map coordinates from the aligned multiscale Zarr back to raw MultiSEM tiles, **you only need to retain the `*invmap*` Zarr directories—nothing else from intermediate stages is required**:
1. Step 2 (`$OUT_ALIGN`; published copy in `/nrs/cellmap/arthurb/aphid/final3`): `invmap.patch256,128,64.stride64,32,16.scales12.k00.01.k0.1.zarr`
2. Step 1 (`$OUT_STITCH`; published copy in `/nrs/cellmap/arthurb/aphid/final`): `stitched-invmap.s0.zarr` and `stitched-invmap-box.s0.zarr`

Intermediate arrays such as `stitched.s0.zarr`, `stitched-mesh.s0.zarr`, `flow.*.zarr`, and `mesh.*.zarr` are **not** needed to invert coordinates once alignment and verification are complete.

# Reproducing `/nrs/cellmap/arthurb/aphid/final3` and Its Transformations

This document specifies the exact code versions, environment, parameters, per-slice overrides, verification procedure, and coordinate reverse-mapping equations used to generate:

```
/nrs/cellmap/arthurb/aphid/final3/multiscale.patch256,128,64.stride64,32,16.scales12.k00.01.k0.1.zarr
```

and all intermediate Step 1 (XY tile-stitching) and Step 2 (Z-plane alignment) transformations, enabling exact replication of the volume and reverse-mapping of any 3D point back to raw unstitched MultiSEM tiles.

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
2. **Untracked local Python dependencies in repo root** (imported via `sys.path[0]`):
   - `./sofima` (`https://github.com/bjarthur/sofima`): branch `useme5`, commit `252d086a0b0083d21e2761ab175d1d01fa48cd03`
   - `./connectomics` (`https://github.com/google-research/connectomics`): branch `main`, commit `ff3c8ae`
3. **Python / Conda environment (`multi-sem` on LSF `-q gpu_l4`, NVIDIA L4 GPUs):**
   - Python `3.13.2`, `jax 0.4.35`, `numpy 2.2.3`, `scipy 1.15.2`, `opencv (cv2) 4.11.0`, `tensorstore 0.1.80`.
4. **Julia environment (`julia +1.12 --project=.`):**
   - Julia `1.12.x` (`1.12.6` / `1.12.7`) pinned via the repository's committed `Project.toml` and `Manifest.toml` (`Zarr v0.10.0`, `CodecZstd v0.8.7`, `Interpolations v0.16.2`, `ImageTransformations v0.10.2`, `DiskArrays v0.4.19`, `OffsetArrays v1.17.0`, `StaticArrays v1.9.18`, `Morton v0.1.1`, `ProgressMeter v1.11.0`).

### Worktree Setup from Clean Git Clones
```zsh
git clone -b repro-aphid-final3 https://github.com/JaneliaSciComp/SOFIMA-scripts.git multisem
cd multisem

# Clone ./sofima (useme5 branch) and ./connectomics at exact pinned commits:
git clone -b useme5 https://github.com/bjarthur/sofima.git ./sofima
git -C ./sofima checkout 252d086a0b0083d21e2761ab175d1d01fa48cd03

git clone https://github.com/google-research/connectomics.git ./connectomics
git -C ./connectomics checkout ff3c8ae

# Instantiate Project.toml and Manifest.toml for Julia 1.12:
~/.juliaup/bin/julia +1.12 --project=. -e 'using Pkg; Pkg.instantiate()'
```

---

## 3. Step 1: Stitching XY Tiles into 2D Planes

All LSF submissions must be run from an LSF submit host (e.g., `ssh login1`).

### 3A. Main Stack (`z = 1280 .. 19380`)
The initial full-stack stitch (Jan 20–23, 2026, commit `9b96fb4`) used `overlaps_s0 = (100, 200)` (`(50, 100)` at `scale=1`):

```zsh
OUT_STITCH=/nrs/cellmap/arthurb/aphid/final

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

### 3B. Per-Slice Fallback Overrides (`13` wider-overlap + `6` smaller-patch slices)
Wait for Step 3A to complete (so `$OUT_STITCH/stitched.s0.zarr/.zarray` already exists, causing `1-plane-stitch.sh` to set `write_metadata=0` automatically).

1. **13 wider-overlap slices (`patch_size = 64`, `margins = 150,50,150,50`, `overlaps = 100,200,400,800`)** — re-stitched Jan 23, 2026 (commit `3a79078`) after `overlaps = 100,200` returned `inf` coarse offsets:
   - **`z = 2111, 2129, 2137, 2172, 2523, 2988, 3369, 3792, 4132, 4525, 4780, 7819, 9394`**

```zsh
for z in 2111 2129 2137 2172 2523 2988 3369 3792 4132 4525 4780 7819 9394; do
    ./1-plane-stitch.sh 1 64 4 0.01 0.1 150,50,150,50 $z $z $OUT_STITCH 1024 100,200,400,800
done
```

2. **6 smaller-patch slices (`patch_size = 32`, `margins = 150,50,50,10`, `overlaps = 100,200,400,800`)** — re-stitched Feb 18 – Mar 12, 2026 (commit `bf7d02a` / `3fe56cf`) for slices that still returned `inf` coarse offsets at `patch_size = 64`:
   - **`z = 5528, 15990, 15991, 16004, 16005, 16068`**

```zsh
for z in 5528 15990 15991 16004 16005 16068; do
    ./1-plane-stitch.sh 1 32 4 0.01 0.1 150,50,50,10 $z $z $OUT_STITCH 1024 100,200,400,800
done
```

### Step 1 Outputs Written to `$OUT_STITCH`
1. `stitched.s0.zarr` — `uint8`, C-order `[19381, 16500, 21126]`, chunks `[1, 1024, 1024]`, Zstd level 3.
2. `stitched-mesh.s0.zarr` — `float32`, C-order `[19381, 6, 2, 1031, 880]`, forward `s0` coordinate maps (`stride_s0 = 8` px) for the 6 tiles.
3. `stitched-invmap.s0.zarr` — `float32`, C-order `[19381, 6, 2, 1280, 1152]`, per-tile absolute inverse coordinate maps `(x_raw, y_raw)` padded with `NaN`.
4. `stitched-invmap-box.s0.zarr` — `int32`, C-order `[19381, 6, 9]`, per-tile grid origins and margins `[x0_grid, y0_grid, w_valid, h_valid, stride_s0, margin_top, margin_bottom, margin_left, margin_right]`.

---

## 4. Step 2: Aligning Adjacent Z Planes & Building Multiscale Pyramid

Symlink the Step 1 outputs into `$OUT_ALIGN` and run `N-planes-align.sh`:

```zsh
OUT_ALIGN=/nrs/cellmap/arthurb/aphid/final3
mkdir -p $OUT_ALIGN
ln -s $OUT_STITCH/stitched.s0.zarr $OUT_ALIGN/stitched.s0.zarr
ln -s $OUT_STITCH/stitched-mesh.s0.zarr $OUT_ALIGN/stitched-mesh.s0.zarr
ln -s $OUT_STITCH/stitched-invmap.s0.zarr $OUT_ALIGN/stitched-invmap.s0.zarr
ln -s $OUT_STITCH/stitched-invmap-box.s0.zarr $OUT_ALIGN/stitched-invmap-box.s0.zarr

./N-planes-align.sh "data-aphid-N-planes" $OUT_ALIGN 1280 19380 256,128,64 64,32,16 1,2 0.01 0.1 256 128 64 64
```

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
~/.juliaup/bin/julia +1.12 --project=. -t auto ./verify-zarr.jl \
    /nrs/cellmap/arthurb/aphid/final3/multiscale.patch256,128,64.stride64,32,16.scales12.k00.01.k0.1.zarr/s0 \
    /nrs/cellmap/arthurb/aphid/final3-regen/multiscale.patch256,128,64.stride64,32,16.scales12.k00.01.k0.1.zarr/s0
```

*(Canary verification on Z-chunk `161` / `z = 10304..10367` around `midz = 10330` confirmed `20,348 / 20,348` compressed Zstd chunk files (`16,495.22 MB`) and `100%` of decompressed voxels are byte-for-byte identical (`voxel_mismatches = 0, max_abs_diff = 0`).)*

### 5B. Reverse-Map Points from Aligned Zarr to Raw Tiles (`reverse-map.jl`)
Maps 0-based Neuroglancer coordinates `x,y,z` at any pyramid level (`--level 0..4`) through Step 2 (`invmap.*.zarr`, using the exact `BSpline(Linear())` + `sx, sy` convention from `warp.jl`) and Step 1 (`stitched-invmap.s0.zarr` + `stitched-invmap-box.s0.zarr`, respecting painter's order and tile margins) back to `(tile_id, x_raw, y_raw)` in the raw MultiSEM HDF5 tile:

```zsh
~/.juliaup/bin/julia +1.12 --project=. ./reverse-map.jl \
    --align-basepath /nrs/cellmap/arthurb/aphid/final3 \
    --stitch-basepath /nrs/cellmap/arthurb/aphid/final \
    --level 0 \
    10000,4000,10330
```

### 5C. Minimal Files Needed to Reverse the Transforms
To reverse-map coordinates from the aligned multiscale Zarr back to raw MultiSEM tiles, **you only need to retain the `*invmap*` Zarr directories—nothing else from intermediate stages is required**:
1. Step 2 (`$OUT_ALIGN`): `invmap.patch256,128,64.stride64,32,16.scales12.k00.01.k0.1.zarr`
2. Step 1 (`$OUT_STITCH`): `stitched-invmap.s0.zarr` and `stitched-invmap-box.s0.zarr`

Intermediate arrays such as `stitched.s0.zarr`, `stitched-mesh.s0.zarr`, `flow.*.zarr`, and `mesh.*.zarr` are **not** needed to invert coordinates once alignment and verification are complete.

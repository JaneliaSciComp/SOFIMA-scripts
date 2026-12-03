#!/usr/bin/env python3
"""
Parallel CPU impulse scanner comparing a surviving reference aligned s0 Zarr against
Step-1 stitched.s0.zarr warped through Section 4's initial Step-2 invmap.*.zarr.

Writes a compressed .npz (default: scan_1280_6625.npz) containing per-slice 6-tile
phase-cross-correlation residual shifts (du), patch texture standard deviations (stds),
max absolute pixel diffs (max_adiff), and outer crop borders (b_lft, b_rgt).

Consumed by N-planes-reanchor-mesh.py (--scan-npz) to auto-flag every slice where
discrete 2nd-difference d2z > 0.15 px or 1st-difference dz1 > 0.25 px (plus z-1, z-2).
"""
import argparse
import concurrent.futures as cf
import os
import time
import numpy as np
import tensorstore as ts
from scipy.ndimage import map_coordinates
from skimage.registration import phase_cross_correlation

# 6 chunk-aligned 128x128 probes, one well inside each of the 6 tiles (0,0)..(2,1):
# Chunk indices: ix in [30, 81, 132] -> x0 = [3840, 10368, 16896]
#                iy in [30, 89]      -> y0 = [3840, 11392]
PROBES = [
    (3840, 3840),    # Tile (0,0)
    (10368, 3840),   # Tile (1,0)
    (16896, 3840),   # Tile (2,0)
    (3840, 11392),   # Tile (0,1)
    (10368, 11392),  # Tile (1,1)
    (16896, 11392),  # Tile (2,1)
]
BORDER_YS = [3900, 11450]


def scan_zchunk(
    zc: int,
    ref_path: str,
    st_path: str,
    inv_path: str,
    z_min: int,
    z_max: int,
):
    z0 = max(z_min, zc * 64)
    z1 = min(z_max + 1, (zc + 1) * 64)
    if z0 >= z1:
        return None
    nz = z1 - z0

    ref = ts.open({"driver": "zarr", "kvstore": {"driver": "file", "path": ref_path}}).result()
    st = ts.open({"driver": "zarr", "kvstore": {"driver": "file", "path": st_path}}).result()
    inv = ts.open({"driver": "zarr", "kvstore": {"driver": "file", "path": inv_path}}).result()

    h_img = int(ref.shape[1])
    w_img = int(ref.shape[2])

    # Read invmap block for [z0:z1] once: shape (2, nz, 516, 661)
    im_blk = inv[:, z0:z1, :, :].read().result()

    # Read REF 128x128 blocks for all 6 probes across [z0:z1] (1 Zstd chunk read per probe)
    ref_probes = []
    for (px, py) in PROBES:
        ref_probes.append(ref[z0:z1, py:py + 128, px:px + 128].read().result())

    # Read REF left/right border strips (width 1536 px = 12 chunks)
    ref_lft = [ref[z0:z1, by, 0:1536].read().result() for by in BORDER_YS]
    ref_rgt = [ref[z0:z1, by, w_img - 1536:w_img].read().result() for by in BORDER_YS]

    du = np.full((nz, 6, 2), np.nan, dtype=np.float32)
    stds = np.zeros((nz, 6), dtype=np.float32)
    max_adiff = np.zeros((nz, 6), dtype=np.float32)
    b_lft = np.zeros((nz, 2, 2), dtype=np.int32)  # [iz, by_idx, (ref, reg)]
    b_rgt = np.zeros((nz, 2, 2), dtype=np.int32)

    for iz in range(nz):
        z = z0 + iz
        im0 = im_blk[0, iz]
        im1 = im_blk[1, iz]

        for pi, (px, py) in enumerate(PROBES):
            rp = ref_probes[pi][iz].astype(np.float32)
            stds[iz, pi] = float(rp.std())
            yg, xg = np.meshgrid(
                np.arange(py, py + 128, dtype=np.float32),
                np.arange(px, px + 128, dtype=np.float32),
                indexing="ij",
            )
            dx = map_coordinates(im0, [yg / 32.0, xg / 32.0], order=1, mode="nearest")
            dy = map_coordinates(im1, [yg / 32.0, xg / 32.0], order=1, mode="nearest")
            sy = yg + dy
            sx = xg + dx
            if np.any(np.isnan(sy)) or np.any(np.isnan(sx)):
                continue
            y_lo = max(0, int(np.floor(sy.min())) - 4)
            y_hi = min(h_img, int(np.ceil(sy.max())) + 4)
            x_lo = max(0, int(np.floor(sx.min())) - 4)
            x_hi = min(w_img, int(np.ceil(sx.max())) + 4)
            sp = st[z, y_lo:y_hi, x_lo:x_hi].read().result().astype(np.float32)
            wp = map_coordinates(sp, [sy - y_lo, sx - x_lo], order=3, mode="constant", cval=0.0)
            max_adiff[iz, pi] = float(np.max(np.abs(rp - wp)))
            if stds[iz, pi] >= 2.5 and sp.std() >= 2.5:
                sh, _, _ = phase_cross_correlation(rp, wp, upsample_factor=20)
                du[iz, pi, 0] = float(sh[1])  # dx
                du[iz, pi, 1] = float(sh[0])  # dy

        # Border strips at y = 3900, 11450
        for bi, by in enumerate(BORDER_YS):
            rl = ref_lft[bi][iz]
            rr = ref_rgt[bi][iz]
            b_lft[iz, bi, 0] = int(np.argmax(rl > 0)) if np.any(rl > 0) else -1
            b_rgt[iz, bi, 0] = w_img - 1 - int(np.argmax(rr[::-1] > 0)) if np.any(rr > 0) else -1

            # Left strip in candidate
            xl = np.arange(0, 1536, dtype=np.float32)
            yl = np.full_like(xl, float(by))
            dxl = map_coordinates(im0, [yl / 32.0, xl / 32.0], order=1, mode="nearest")
            dyl = map_coordinates(im1, [yl / 32.0, xl / 32.0], order=1, mode="nearest")
            sxl, syl = xl + dxl, yl + dyl
            valid_l = (~np.isnan(sxl)) & (~np.isnan(syl)) & (sxl >= 0) & (sxl < w_img) & (syl >= 0) & (syl < h_img)
            if np.any(valid_l):
                ylo = max(0, int(np.floor(syl[valid_l].min())) - 2)
                yhi = min(h_img, int(np.ceil(syl[valid_l].max())) + 3)
                xhi = min(w_img, int(np.ceil(sxl[valid_l].max())) + 3)
                sl = st[z, ylo:yhi, 0:xhi].read().result()
                sxi = np.clip(np.rint(sxl).astype(np.int32), 0, xhi - 1)
                syi = np.clip(np.rint(syl).astype(np.int32) - ylo, 0, yhi - ylo - 1)
                wl = np.where(valid_l, sl[syi, sxi], 0)
                b_lft[iz, bi, 1] = int(np.argmax(wl > 0)) if np.any(wl > 0) else -1
            else:
                b_lft[iz, bi, 1] = -1

            # Right strip in candidate
            xr = np.arange(w_img - 1536, w_img, dtype=np.float32)
            yr = np.full_like(xr, float(by))
            dxr = map_coordinates(im0, [yr / 32.0, xr / 32.0], order=1, mode="nearest")
            dyr = map_coordinates(im1, [yr / 32.0, xr / 32.0], order=1, mode="nearest")
            sxr, syr = xr + dxr, yr + dyr
            valid_r = (~np.isnan(sxr)) & (~np.isnan(syr)) & (sxr >= 0) & (sxr < w_img) & (syr >= 0) & (syr < h_img)
            if np.any(valid_r):
                ylo = max(0, int(np.floor(syr[valid_r].min())) - 2)
                yhi = min(h_img, int(np.ceil(syr[valid_r].max())) + 3)
                xlo = max(0, int(np.floor(sxr[valid_r].min())) - 2)
                sr = st[z, ylo:yhi, xlo:w_img].read().result()
                sxi = np.clip(np.rint(sxr).astype(np.int32) - xlo, 0, w_img - xlo - 1)
                syi = np.clip(np.rint(syr).astype(np.int32) - ylo, 0, yhi - ylo - 1)
                wr = np.where(valid_r, sr[syi, sxi], 0)
                b_rgt[iz, bi, 1] = w_img - 1 - int(np.argmax(wr[::-1] > 0)) if np.any(wr > 0) else -1
            else:
                b_rgt[iz, bi, 1] = -1

    return (z0, z1, du, stds, max_adiff, b_lft, b_rgt)


def main():
    ap = argparse.ArgumentParser(
        description="Scan z_min..z_max for Step-1/Step-2 impulse slices relative to a reference s0 Zarr"
    )
    ap.add_argument("basepath_s2", help="Step-2 output directory containing invmap.<params>.zarr")
    ap.add_argument("basepath_s1", help="Step-1 output directory containing stitched.s0.zarr")
    ap.add_argument("ref_s0_path", help="Reference aligned multiscale s0 Zarr path")
    ap.add_argument("out_npz", help="Output .npz path (e.g. $OUT_ALIGN/scan_1280_6625.npz)")
    ap.add_argument("--params", default="patch256,128,64.stride64,32,16.scales12.k00.01.k0.1")
    ap.add_argument("--z-min", type=int, default=1280, help="Lowest Z slice to scan (inclusive)")
    ap.add_argument("--z-max", type=int, default=6625, help="Highest Z slice to scan (inclusive)")
    ap.add_argument("--workers", type=int, default=16, help="Number of parallel worker processes")
    args = ap.parse_args()

    st_path = os.path.join(args.basepath_s1, "stitched.s0.zarr")
    inv_path = os.path.join(args.basepath_s2, f"invmap.{args.params}.zarr")
    z_min, z_max = args.z_min, args.z_max
    assert z_min <= z_max, f"Expected z_min <= z_max, got {z_min} > {z_max}"

    t0 = time.time()
    zchunks = list(range(z_min // 64, z_max // 64 + 1))
    nz_tot = z_max - z_min + 1
    du_all = np.full((nz_tot, 6, 2), np.nan, dtype=np.float32)
    stds_all = np.zeros((nz_tot, 6), dtype=np.float32)
    adiff_all = np.zeros((nz_tot, 6), dtype=np.float32)
    blft_all = np.zeros((nz_tot, 2, 2), dtype=np.int32)
    brgt_all = np.zeros((nz_tot, 2, 2), dtype=np.int32)

    print(
        f"Scanning {nz_tot} slices (z={z_min}..{z_max}) across {len(zchunks)} Z-chunks with {args.workers} workers...",
        flush=True,
    )
    done = 0
    with cf.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(scan_zchunk, zc, args.ref_s0_path, st_path, inv_path, z_min, z_max): zc
            for zc in zchunks
        }
        for fut in cf.as_completed(futs):
            res = fut.result()
            done += 1
            if res is None:
                continue
            z0, z1, du, stds, mad, bl, br = res
            i0, i1 = z0 - z_min, z1 - z_min
            du_all[i0:i1] = du
            stds_all[i0:i1] = stds
            adiff_all[i0:i1] = mad
            blft_all[i0:i1] = bl
            brgt_all[i0:i1] = br
            if done % 15 == 0 or done == len(zchunks):
                print(f"  completed {done}/{len(zchunks)} Z-chunks ({time.time() - t0:.1f}s)", flush=True)

    zs = np.arange(z_min, z_max + 1, dtype=np.int32)
    out_dir = os.path.dirname(os.path.abspath(args.out_npz))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    tmp_npz = f"{args.out_npz}.tmp.{os.getpid()}.npz"
    np.savez_compressed(
        tmp_npz,
        zs=zs,
        du=du_all,
        stds=stds_all,
        max_adiff=adiff_all,
        b_lft=blft_all,
        b_rgt=brgt_all,
    )
    os.replace(tmp_npz, args.out_npz)
    print(f"Saved {args.out_npz} in {time.time() - t0:.1f}s", flush=True)

    # Diagnostic impulse summary
    good = stds_all >= 8.0
    du_clean = np.where(good[:, :, None], du_all, np.nan)
    dz1 = np.zeros(nz_tot, dtype=np.float32)
    dz1[:-1] = np.nanmax(np.linalg.norm(du_clean[:-1] - du_clean[1:], axis=2), axis=1)
    d2z = np.zeros(nz_tot, dtype=np.float32)
    d2z[1:-1] = np.nanmax(np.linalg.norm(du_clean[2:] - 2.0 * du_clean[1:-1] + du_clean[:-2], axis=2), axis=1)

    reanchor_triggers = np.where(((d2z > 0.15) | (dz1 > 0.25)) & (zs <= 5597))[0]
    print(
        f"Re-anchor impulse triggers in z <= 5597 (d2z > 0.15 or dz1 > 0.25): {len(reanchor_triggers)} slices",
        flush=True,
    )


if __name__ == "__main__":
    main()

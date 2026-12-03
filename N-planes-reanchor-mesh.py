#!/usr/bin/env python3
"""
Re-anchors Step-2 3D alignment mesh planes directly to a reference aligned s0 Zarr
using 3-scale (s = 2, 1, 0) pre-targeted masked normalized cross-correlation
(JAXMaskedXCorrWithStatsCalculator) at jump/checkpoint slices, with standard
SOFIMA elastic inter-plane cascade (N-planes-mesh) on clean intervening slices.

Used on branch repro-aphid-final3 for z = 1280..5597 where ~17 historical Jan 20, 2026
Step-1 slices had wider tile-seam relaxation in the original deleted stitched.s0.zarr,
keeping mesh and invmap locked to < 0.15 px of the surviving final3 multiscale volume
all the way down to z = 1280 for accurate end-to-end 3D reverse-map.jl queries.
"""
import argparse
import importlib
import os
import sys
import time

# Ensure repo + vendored sofima/connectomics are on sys.path
REPO_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO_DIR)
sys.path.insert(0, os.path.join(REPO_DIR, "sofima"))
sys.path.insert(0, os.path.join(REPO_DIR, "connectomics"))

import jax.numpy as jnp
import numpy as np
import tensorstore as ts
from skimage.transform import downscale_local_mean
from sofima import flow_field, flow_utils, map_utils, mesh


# Historical Step-1 seam-impulse slices in z <= 5597 identified by full 5,346-slice scan
DEFAULT_IMPULSE_SLICES = (
    5597, 5528, 5288, 5287, 5137,
    4780, 4778, 4770, 4525, 4523,
    4234, 3900, 3792, 2523,
    2172, 2165, 2164, 2160, 2159, 2150, 2145, 2140,
    2129, 2111, 2110, 2109, 2102, 2098, 2094,
)


def build_reanchor_set(
    z_hi: int,
    z_lo: int,
    checkpoint_every: int = 32,
    scan_npz: str | None = None,
) -> set[int]:
    reanchor = {z_hi, z_lo}
    for z_imp in DEFAULT_IMPULSE_SLICES:
        for dz in (0, -1, -2):
            zc = z_imp + dz
            if z_lo <= zc <= z_hi:
                reanchor.add(zc)
    if scan_npz:
        if not os.path.exists(scan_npz):
            raise FileNotFoundError(f"--scan-npz file not found: {scan_npz}")
        d = np.load(scan_npz)
        zs = d["zs"]
        good = d["stds"] >= 8.0
        du_clean = np.where(good[:, :, None], d["du"], np.nan)
        dz1 = np.zeros(len(zs), dtype=np.float32)
        dz1[:-1] = np.nanmax(np.linalg.norm(du_clean[:-1] - du_clean[1:], axis=2), axis=1)
        d2z = np.zeros(len(zs), dtype=np.float32)
        d2z[1:-1] = np.nanmax(np.linalg.norm(du_clean[2:] - 2.0 * du_clean[1:-1] + du_clean[:-2], axis=2), axis=1)
        for idx in np.where((d2z > 0.15) | (dz1 > 0.25))[0]:
            z_imp = int(zs[idx])
            if z_imp <= 5597:
                for dz in (0, -1, -2):
                    zc = z_imp + dz
                    if z_lo <= zc <= z_hi:
                        reanchor.add(zc)
    if checkpoint_every > 0:
        for zc in range(z_lo, z_hi + 1):
            if zc % checkpoint_every == 0:
                reanchor.add(zc)
    return reanchor


def align_stitched_to_ref(
    mfc: flow_field.JAXMaskedXCorrWithStatsCalculator,
    st_z: np.ndarray,
    ref_z: np.ndarray,
    init_mesh: np.ndarray,
    ref_config: mesh.IntegrationConfig,
) -> tuple[np.ndarray, float, float, float, int]:
    """
    Refines init_mesh (shape (2, 1, H_grid, W_grid), s0 px units, stride=32) so
    stitched[z] aligns directly to ref[z] across scales s=(2, 1, 0).
    """
    h_grid, w_grid = init_mesh.shape[2], init_mesh.shape[3]
    curr_est = init_mesh[:, 0, :, :].astype(np.float32).copy()

    ref_imgs = {
        0: ref_z,
        1: downscale_local_mean(ref_z, (2, 2)).astype(np.float32),
        2: downscale_local_mean(ref_z, (4, 4)).astype(np.float32),
    }
    st_imgs = {
        0: st_z,
        1: downscale_local_mean(st_z, (2, 2)).astype(np.float32),
        2: downscale_local_mean(st_z, (4, 4)).astype(np.float32),
    }

    dv_scales = []
    for s, ps, stp, bsz in [(2, 128, 8, 512), (1, 128, 16, 512), (0, 64, 32, 1024)]:
        tg = curr_est / (2 ** s)
        raw = mfc.flow_field(
            ref_imgs[s],
            st_imgs[s],
            patch_size=(ps, ps),
            step=(stp, stp),
            batch_size=bsz,
            pre_targeting_field=tg,
            pre_targeting_step=(stp, stp),
        )
        pad = ps // 2 // stp
        padded = np.pad(raw, [[0, 0], [pad, pad], [pad, pad]], constant_values=np.nan)
        padded = padded[:, :h_grid, :w_grid]
        res_s0 = padded.copy()
        res_s0[:2] = res_s0[:2] * (2 ** s) - init_mesh[:, 0, :, :]
        cleaned = flow_utils.clean_flow(
            res_s0[:, None, :, :],
            min_peak_ratio=1.6,
            min_peak_sharpness=1.6,
            max_magnitude=40,
            max_deviation=10,
        )
        dv_scales.append(cleaned)

    dv_rec = flow_utils.reconcile_flows(
        [dv_scales[2], dv_scales[1], dv_scales[0]],
        max_gradient=0,
        max_deviation=10,
        min_patch_size=100,
    )

    target_mesh = init_mesh + dv_rec
    x_rel, _, steps = mesh.relax_mesh(
        init_mesh.astype(np.float32),
        target_mesh.astype(np.float32),
        ref_config,
    )
    valid_pct = 100.0 * float(np.isfinite(dv_rec[0]).mean())
    med_dx = float(np.nanmedian(dv_rec[0]))
    med_dy = float(np.nanmedian(dv_rec[1]))
    return np.array(x_rel), valid_pct, med_dx, med_dy, int(steps)


def main():
    ap = argparse.ArgumentParser(description="Pre-targeted Method C downward mesh re-anchoring")
    ap.add_argument("data_loader", help="Data loader module name, e.g. data-aphid-N-planes")
    ap.add_argument("basepath_s2", help="Step-2 directory containing flow.*.zarr and mesh.*.zarr")
    ap.add_argument("basepath_s1", help="Step-1 directory containing stitched.s0.zarr")
    ap.add_argument("ref_s0_path", help="Reference aligned multiscale s0 Zarr path")
    ap.add_argument("z_hi", type=int, help="Upper Z slice of slab (inclusive, e.g. 5597)")
    ap.add_argument("z_lo", type=int, help="Lower Z slice of slab (inclusive, e.g. 5360)")
    ap.add_argument("--params", default="patch256,128,64.stride64,32,16.scales12.k00.01.k0.1")
    ap.add_argument("--checkpoint-every", type=int, default=32)
    ap.add_argument("--scan-npz", default="", help="Optional scan_1280_6625.npz path for auto-flagging impulses")
    ap.add_argument("--seed-from-above", action="store_true",
                    help="Seed z_hi from exact mesh[z_hi+1] via flow[z_hi+1] instead of 2-pass self-seeding from existing mesh[z_hi]")
    args = ap.parse_args()

    assert args.z_hi >= args.z_lo, f"Expected downward slab z_hi >= z_lo, got {args.z_hi} < {args.z_lo}"

    dataN = importlib.import_module(os.path.basename(args.data_loader))
    ctx = ts.Context({"file_io_concurrency": {"limit": 4}, "data_copy_concurrency": {"limit": 4}})
    ref_ts = ts.open({"driver": "zarr", "kvstore": {"driver": "file", "path": args.ref_s0_path}}, context=ctx).result()
    st_ts = ts.open({"driver": "zarr", "kvstore": {"driver": "file", "path": os.path.join(args.basepath_s1, "stitched.s0.zarr")}}, context=ctx).result()

    std_config = mesh.IntegrationConfig(
        dt=0.001, gamma=0.0, k0=0.01, k=0.1,
        stride=(16, 16), num_iters=1000, max_iters=100000,
        stop_v_max=0.005, dt_max=1000, start_cap=0.01,
        final_cap=10, prefer_orig_order=True,
    )
    ref_config = mesh.IntegrationConfig(
        dt=0.001, gamma=0.0, k0=0.05, k=0.1,
        stride=(16, 16), num_iters=1000, max_iters=100000,
        stop_v_max=0.005, dt_max=1000, start_cap=0.5,
        final_cap=10, prefer_orig_order=True,
    )

    mfc = flow_field.JAXMaskedXCorrWithStatsCalculator()
    origin = jnp.array([0.0, 0.0])
    reanchor_set = build_reanchor_set(args.z_hi, args.z_lo, args.checkpoint_every, args.scan_npz or None)
    print(f"Slab [{args.z_hi} -> {args.z_lo}] ({args.z_hi - args.z_lo + 1} slices), "
          f"re-anchoring {len(reanchor_set)} slices: {sorted(reanchor_set, reverse=True)}", flush=True)

    # Open existing mesh.*.zarr with write_metadata=0 so parallel slabs safely write disjoint Z chunks
    sample_mesh = np.array(dataN.load_mesh(args.basepath_s2, args.params, args.z_hi, args.z_hi))
    fid = dataN.create_mesh(sample_mesh.shape, args.basepath_s2, args.params, 0)

    solved = None
    t_slab = time.time()
    for z in range(args.z_hi, args.z_lo - 1, -1):
        t0 = time.time()
        if z == args.z_hi:
            st_z = st_ts[z, :, :].read().result()
            ref_z = ref_ts[z, :, :].read().result()
            if args.seed_from_above:
                mesh_above = np.array(dataN.load_mesh(args.basepath_s2, args.params, z + 1, z + 1))
                fl = -dataN.load_flow(args.basepath_s2, args.params, z + 1)
                prev = np.array(map_utils.compose_maps_fast(fl[:, 0:1, ...], origin, 32, mesh_above, origin, 32))
                solved, vpct, mdx, mdy, stp = align_stitched_to_ref(mfc, st_z, ref_z, prev, ref_config)
                print(f"  z={z} [TOP SEED-ABOVE]: valid={vpct:5.1f}% med_dv=({mdx:+.2f},{mdy:+.2f})px steps={stp} ({time.time()-t0:.1f}s)", flush=True)
            else:
                init_m = sample_mesh.copy()
                m1, vpct1, mdx1, mdy1, stp1 = align_stitched_to_ref(mfc, st_z, ref_z, init_m, ref_config)
                solved, vpct2, mdx2, mdy2, stp2 = align_stitched_to_ref(mfc, st_z, ref_z, m1, ref_config)
                print(f"  z={z} [TOP 2-PASS]: p1_med=({mdx1:+.2f},{mdy1:+.2f})px -> p2_valid={vpct2:5.1f}% med_dv=({mdx2:+.2f},{mdy2:+.2f})px steps={stp1}+{stp2} ({time.time()-t0:.1f}s)", flush=True)
        else:
            fl = -dataN.load_flow(args.basepath_s2, args.params, z + 1)
            prev = np.array(map_utils.compose_maps_fast(fl[:, 0:1, ...], origin, 32, solved, origin, 32))
            if z in reanchor_set:
                st_z = st_ts[z, :, :].read().result()
                ref_z = ref_ts[z, :, :].read().result()
                solved, vpct, mdx, mdy, stp = align_stitched_to_ref(mfc, st_z, ref_z, prev, ref_config)
                print(f"  z={z} [RE-ANCHOR]: valid={vpct:5.1f}% med_dv=({mdx:+.2f},{mdy:+.2f})px steps={stp} ({time.time()-t0:.1f}s)", flush=True)
            else:
                x_rel, _, _ = mesh.relax_mesh(np.zeros_like(solved), prev, std_config)
                solved = np.array(x_rel)
                if z % 50 == 0:
                    print(f"  z={z} [CASCADE]: ({time.time()-t0:.1f}s, elapsed={(time.time()-t_slab)/60:.1f}m)", flush=True)
        dataN.write_mesh_plane(fid, solved, z)

    print(f"Slab [{args.z_hi} -> {args.z_lo}] COMPLETE in {(time.time()-t_slab)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()

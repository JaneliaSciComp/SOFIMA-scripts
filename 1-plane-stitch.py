#!/usr/bin/env python

# takes tiles in a plane and stitches them together

# a derivative of https://github.com/google-research/sofima/blob/main/notebooks/em_stitching.ipynb

# a GPU and 1 core needed

import sys
import os
import argparse
import functools as ft
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime

import importlib

debug = False  # save unstitched but warped tiles

# Parse command line arguments
parser = argparse.ArgumentParser(
    description="Takes a pair of slices and aligns them - GPU intensive processing"
)
parser.add_argument(
    "data_loader",
    help="Data loader module name, e.g., data-test-2-planes"
)
parser.add_argument(
    "z",
    type=int,
    help="slice of interest"
)
parser.add_argument(
    "scale",
    help="the spatial resolution to use when computing the flow field"
)
parser.add_argument(
    "patch_size",
    type=int,
    help="Side length of (square) patch for processing (in pixels, e.g., 32)",
)
parser.add_argument(
    "stride",
    type=int,
    help="Distance of adjacent patches (in pixels, e.g., 8)"
)
parser.add_argument(
    "k0",
    type=float,
    help="spring constant for inter-section springs"
)
parser.add_argument(
    "k",
    type=float,
    help="spring constant for intra-section springs"
)
parser.add_argument(
    "margins",
    help="a comma-separated list specifying the pixels to crop from the (top, bottom, left, right) of each tile when warping.  e.g. 150,50,150,50"
)
parser.add_argument(
    "outpath",
    help="path to save the results"
)
parser.add_argument(
    "write_metadata",
    type=int,
    help="whether to write the zarr metadata for not"
)
parser.add_argument(
    "chunk_size",
    type=int,
    help="of the zarr output",
)
parser.add_argument(
    "--overlaps",
    default="100,200,400,800",
    help="comma-separated tile overlaps (in s0 pixels) to test during coarse rigid stitching",
)
parser.add_argument(
    "--coarse-offsets",
    default="",
    help="';'-separated overrides of coarse tile-pair offsets, applied after they are estimated; "
         "H,x,y is the pair (x,y)->(x+1,y) and V,x,y the pair (x,y)->(x,y+1); the value is "
         "<x offset>:<y offset> in pixels at <scale>, e.g. 'H,0,0=-76:-10;V,1,0=-1:-125'",
)
parser.add_argument(
    "--z-range",
    default=None,
    help="optional min_z,max_z batch range recorded in .zattrs provenance",
)
parser.add_argument(
    "--record-provenance",
    type=int,
    default=None,
    help="whether this worker records the batch provenance entry in .zattrs (defaults to write_metadata)",
)

args = parser.parse_args()

data_loader = args.data_loader
z = args.z
scale_int = int(args.scale)
patch_size = args.patch_size
stride = args.stride
k0 = args.k0
k = args.k
margins = tuple(int(x) for x in args.margins.split(','))
outpath = args.outpath
write_metadata = args.write_metadata
chunk_size = args.chunk_size
overlaps_s0 = tuple(int(x) for x in args.overlaps.split(','))

print("data_loader =", data_loader)
print("z =", z)
print("scale =", scale_int)
print("patch_size =", patch_size)
print("stride =", stride)
print("k0 =", k0)
print("k =", k)
print("margins =", margins)
print("outpath =", outpath)
print("write_metadata =", write_metadata)
print("chunk_size =", chunk_size)
print("overlaps_s0 =", overlaps_s0)
print("coarse_offsets =", args.coarse_offsets)

data = importlib.import_module(os.path.basename(data_loader))

print(datetime.now(), 'loading data')
planepath = data.get_tilepath(z)
tile_map = data.load_data(planepath, scale_int)

print(datetime.now(), 'compute coarse offsets')
from sofima import stitch_rigid
cx, cy = stitch_rigid.compute_coarse_offsets(data.tile_space, tile_map,
            overlaps_xy=(tuple(x//2**scale_int for x in overlaps_s0),
                         tuple(x//2**scale_int for x in overlaps_s0)),
            min_overlap=patch_size)
# the estimate for a tile pair can depend on which convolution algorithm XLA picks at run time (it is
# used to find correlation peaks), so log what was found and allow it to be pinned
for item in [t for t in args.coarse_offsets.split(";") if t]:
    pair, value = item.split("=")
    kind, px, py = pair.split(",")
    arr = cx if kind == "H" else cy
    arr[:, 0, int(py), int(px)] = [float(v) for v in value.split(":")]
print("cx =", np.squeeze(cx).tolist())
print("cy =", np.squeeze(cy).tolist())
if np.any(np.isinf(cx)) or np.any(np.isinf(cy)):
    print("ERROR: some coarse offsets are infinite! exiting")
    exit()

print(datetime.now(), 'optimize coarse mesh')
coarse_mesh = stitch_rigid.optimize_coarse_mesh(cx, cy)

if debug:
    for key in tile_map.keys():
        kstr = str(key).replace(' ','')
        np.save(os.path.join(outpath, "tile-map"+kstr+".npy"), tile_map[key])
    np.save(os.path.join(outpath, "cx.npy"), cx)
    np.save(os.path.join(outpath, "cy.npy"), cy)
    np.save(os.path.join(outpath, "coarse-mesh.npy"), coarse_mesh)
    

print(datetime.now(), 'compute flow map')
from sofima import stitch_elastic

# The stride (in pixels) specifies the resolution at which to compute the flow
# fields between tile pairs. This is the same as the resolution at which the
# mesh is later optimized. The more deformed the tiles initially are, the lower
# the stride needs to be to get good stitching results.
cx = np.squeeze(cx)
cy = np.squeeze(cy)
fine_x, offsets_x = stitch_elastic.compute_flow_map(tile_map, cx, 0,
        stride=(stride, stride), patch_size=(patch_size, patch_size), batch_size=4)  # (x,y) -> (x+1,y)
fine_y, offsets_y = stitch_elastic.compute_flow_map(tile_map, cy, 1,
        stride=(stride, stride), patch_size=(patch_size, patch_size), batch_size=4)  # (x,y) -> (x,y+1)

print(datetime.now(), 'clean flow')
from sofima import flow_utils

kwargs = {"min_peak_ratio": 1.4, "min_peak_sharpness": 1.4,
          "max_deviation": 5, "max_magnitude": 0}
fine_x2 = {k: flow_utils.clean_flow(v[:, np.newaxis, ...], **kwargs)[:, 0, :, :]
          for k, v in fine_x.items()}
fine_y2 = {k: flow_utils.clean_flow(v[:, np.newaxis, ...], **kwargs)[:, 0, :, :]
          for k, v in fine_y.items()}

kwargs = {"min_patch_size": 10, "max_gradient": -1, "max_deviation": -1}
fine_x3 = {k: flow_utils.reconcile_flows([v[:, np.newaxis, ...]], **kwargs)[:, 0, :, :]
          for k, v in fine_x2.items()}
fine_y3 = {k: flow_utils.reconcile_flows([v[:, np.newaxis, ...]], **kwargs)[:, 0, :, :]
          for k, v in fine_y2.items()}

print(datetime.now(), 'aggregate arrays')
from sofima import mesh

data_x = (cx, fine_x3, offsets_x)
data_y = (cy, fine_y3, offsets_y)

fx, fy, x, nbors, key_to_idx = stitch_elastic.aggregate_arrays(
    data_x, data_y, list(tile_map.keys()),
    coarse_mesh[:, 0, ...], stride=(stride, stride),
    tile_shape=next(iter(tile_map.values())).shape)

if debug:
    np.save(os.path.join(outpath, "flow.npy"), x)
    idx_to_key = {v: k for k, v in key_to_idx.items()}
    np.save(os.path.join(outpath, "flow_idx2key.npy"),
            [idx_to_key[i] for i in range(len(idx_to_key))])

print(datetime.now(), 'relax mesh')
@jax.jit
def prev_fn(x):
  target_fn = ft.partial(stitch_elastic.compute_target_mesh, x=x, fx=fx,
                         fy=fy, stride=(stride, stride))
  x = jax.vmap(target_fn)(nbors)
  return jnp.transpose(x, [1, 0, 2, 3])

# These detault settings are expect to work well in most configurations. Perhaps
# the most salient parameter is the elasticity ratio k0 / k. The larger it gets,
# the more the tiles will be allowed to deform to match their neighbors (in which
# case you might want use aggressive flow filtering to ensure that there are no
# inaccurate flow vectors). Lower ratios will reduce deformation, which, depending
# on the initial state of the tiles, might result in visible seams.
config = mesh.IntegrationConfig(dt=0.001, gamma=0., k0=k0, k=k, stride=(stride, stride),
                                num_iters=1000, max_iters=20000, stop_v_max=0.001,
                                dt_max=100, prefer_orig_order=True,
                                start_cap=0.1, final_cap=10., remove_drift=True)

x, ekin, t = mesh.relax_mesh(x, None, config, prev_fn=prev_fn)

if debug:  np.save(os.path.join(outpath, "mesh.npy"), x)

from sofima import warp

# Unpack meshes into a dictionary.
idx_to_key = {v: k for k, v in key_to_idx.items()}
meshes = {idx_to_key[i]: np.array(x[:, i:i+1 :, :]) * 2**scale_int for i in range(x.shape[1])}

print(datetime.now(), 'loading data s0')
tile_map0 = data.load_data(planepath, 0)

# Warp the tiles into a single image.
print(datetime.now(), 'render tiles')
margin_overrides = {k:margins for k in tile_map0.keys()}
stitched, _ = warp.render_tiles(tile_map0, meshes, margin_overrides=margin_overrides,
         stride=(stride * 2**scale_int, stride * 2**scale_int))

print(datetime.now(), 'save plane')
data.save_plane(outpath, z, stitched, write_metadata, chunk_size)

if hasattr(data, 'save_mesh'):
    print(datetime.now(), 'save mesh and invmap')
    any_tile0 = next(iter(tile_map0.values()))
    data.save_mesh(outpath, z, meshes, any_tile0.shape, stride * 2**scale_int, margins, write_metadata)

record_prov = write_metadata if args.record_provenance is None else args.record_provenance
if record_prov:
    import provenance
    z_range = [int(v) for v in args.z_range.split(',')] if args.z_range else [z, z]
    prov_params = {
        "data_loader": data_loader,
        "z_range": z_range,
        "scale": scale_int,
        "patch_size": patch_size,
        "stride": stride,
        "k0": k0,
        "k": k,
        "margins": list(margins),
        "overlaps_s0": list(overlaps_s0),
        "coarse_offsets": args.coarse_offsets,
        "chunk_size": chunk_size,
        "clean_flow": {"min_peak_ratio": 1.4, "min_peak_sharpness": 1.4, "max_deviation": 5, "max_magnitude": 0},
        "reconcile_flows": {"min_patch_size": 10, "max_gradient": -1, "max_deviation": -1},
        "loader_metadata": provenance.extract_loader_metadata(data),
    }
    provenance.record_zarr_provenance(
        os.path.join(outpath, "stitched.s0.zarr"),
        stage="1-plane-stitch",
        parameters=prov_params,
    )
    if hasattr(data, 'save_mesh'):
        for zname in ("stitched-mesh.s0.zarr", "stitched-invmap.s0.zarr", "stitched-invmap-box.s0.zarr"):
            provenance.record_zarr_provenance(
                os.path.join(outpath, zname),
                stage="1-plane-stitch",
                parameters=prov_params,
            )

print(datetime.now(), 'finished!')

if debug:
    stitched = {}
    maxdim = [0,0]
    for k in tile_map.keys():
        tm = {k: tile_map[k]}
        msh = {k: meshes[k]}
        stitched[k], _ = warp.render_tiles(tm, msh, stride=(stride, stride))
        maxdim[0] = max(maxdim[0], stitched[k].shape[0])
        maxdim[1] = max(maxdim[1], stitched[k].shape[1])

    data.save_tiles(outpath, planepath, stitched, maxdim)

#!/usr/bin/env python

# takes a bunch of slices and aligns them

# a derivative of https://github.com/google-research/sofima/blob/main/notebooks/em_alignment.ipynb

# this second part just does the GPU intensive stuff.  it depends on the
# output of N-planes-flow.py

import sys
import os
import argparse
from concurrent import futures
import time

import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt

from connectomics.common import bounding_box
from sofima import flow_field
from sofima import flow_utils
from sofima import map_utils
from sofima import mesh
from datetime import datetime 

import importlib

# Parse command line arguments
parser = argparse.ArgumentParser(
    description="relaxes the springed mesh using the flow field - GPU intensive"
)
parser.add_argument(
    "data_loader",
    help="Data loader module name, e.g., data-test-2-planes"
)
parser.add_argument(
    "basepath",
    help="filepath to stitched planes"
)
parser.add_argument(
    "z0",
    type=int,
    help="lower bound on the planes to align"
)
parser.add_argument(
    "z1",
    type=int,
    help="upper bound on the planes to align"
)
parser.add_argument(
    "patch_size",
    type=str,
    help="Side length of (square) patch for processing (in pixels, e.g., 32)",
)
parser.add_argument(
    "stride",
    type=str,
    help="Distance of adjacent patches (in pixels, e.g., 8)"
)
parser.add_argument(
    "scales",
    help="the spatial resolutions to use when computing the flow field"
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
    "write_metadata",
    type=int,
    help="whether to write the zarr metadata for not"
)
parser.add_argument(
    "--stack-z-range",
    default=None,
    help="optional full min_z,max_z stack range recorded in .zattrs provenance",
)

args = parser.parse_args()

data_loader = args.data_loader
basepath = args.basepath
z0 = args.z0
z1 = args.z1
patch_size = args.patch_size
stride = args.stride
k0 = args.k0
k = args.k
write_metadata = args.write_metadata

stride_int_min = [int(x) for x in args.stride.split(',')][-1]
scales_int = [int(x) for x in args.scales.split(',')]

print("data_loader =", data_loader)
print("basepath =", basepath)
print("z0 =", z0)
print("z1 =", z1)
print("patch_size =", patch_size)
print("stride =", stride)
print("scales =", scales_int)
print("k0 =", k0)
print("k =", k)
print("write_metadata =", write_metadata)

data = importlib.import_module(os.path.basename(data_loader))

params = 'patch'+patch_size+'.stride'+stride+'.scales'+args.scales.replace(",",'')+'.k0'+str(k0)+'.k'+str(k)

flow = data.load_flow(basepath, params, z0)

config = mesh.IntegrationConfig(dt=0.001, gamma=0.0, k0=k0, k=k,
                                stride=(stride_int_min, stride_int_min),
                                num_iters=1000, max_iters=100000,
                                stop_v_max=0.005, dt_max=1000, start_cap=0.01,
                                final_cap=10, prefer_orig_order=True)

solved = np.zeros_like(flow[:, 0:1, ...])
origin = jnp.array([0., 0.])

s_min = min(scales_int)
stride_scale_min = stride_int_min * (2**s_min)

fid = data.create_mesh(solved.shape, basepath, params, write_metadata)
if write_metadata:
  data.write_mesh_plane(fid, solved, z0)
  import provenance
  z_range = [int(v) for v in args.stack_z_range.split(',')] if args.stack_z_range else [min(z0, z1), max(z0, z1)]
  provenance.record_zarr_provenance(
      os.path.join(basepath, f"mesh.{params}.zarr"),
      stage="N-planes-mesh",
      parameters={
          "data_loader": data_loader,
          "z_range": z_range,
          "midz": z0,
          "patch_sizes": [int(v) for v in patch_size.split(',')],
          "strides": [int(v) for v in stride.split(',')],
          "scales": scales_int,
          "stride_scale_min": stride_scale_min,
          "k0": k0,
          "k": k,
          "loader_metadata": provenance.extract_loader_metadata(data),
      },
      upstream_paths=[
          os.path.join(basepath, "stitched.s0.zarr"),
          os.path.join(basepath, f"flow.{params}.zarr"),
      ],
  )

print(datetime.now(), 'composing maps')
for z in range(z0+1, z1+1) if z0 < z1 else range(z0-1, z1-1, -1):
  print(datetime.now(), 'z =', z)
  if z0 < z1:
      flow = data.load_flow(basepath, params, z)
  else:
      flow = -data.load_flow(basepath, params, z+1)
  prev = map_utils.compose_maps_fast(flow[:, 0:1, ...], origin, stride_scale_min,
                                     solved, origin, stride_scale_min)
  x = np.zeros_like(solved)
  x, e_kin, num_steps = mesh.relax_mesh(x, prev, config)
  solved = np.array(x)
  data.write_mesh_plane(fid, solved, z)

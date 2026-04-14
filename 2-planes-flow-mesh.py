#!/usr/bin/env python

# takes a pair of slices and aligns them

# a derivative of https://github.com/google-research/sofima/blob/main/notebooks/em_alignment.ipynb

# this first part just does the GPU intensive stuff

# bsub -Phess -n4 -gpu "num=1" -q gpu_h100 -Is /bin/zsh
# conda run -n multi-sem --no-capture-output python ./2-planes-flow-mesh.py data-hess-2-planes /nrs/hess/data/hess_wafers_60_61/export/zarr_datasets/surface-align/run_20251219_110000/pass03-scale2 flat-w61_serial_080_to_089-w61_s080_r00-top-face.zarr flat-w61_serial_070_to_079-w61_s079_r00-bot-face.zarr 160 8 1024

import os
import argparse
import time
import importlib

import numpy as np
from connectomics.common import bounding_box
from sofima import flow_field
from sofima import flow_utils
from sofima import map_utils
from sofima import mesh
from datetime import datetime

from skimage.transform import downscale_local_mean

# Parse command line arguments
parser = argparse.ArgumentParser(
    description="Takes a pair of slices and aligns them - GPU intensive processing"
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
    "top",
    help="filename of top of one slab"
)
parser.add_argument(
    "bot",
    help="filename of bottom of an adjacent slab"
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
    "batch_size",
    type=int,
    help="Batch size for processing"
)
parser.add_argument(
    "debug",
    type=int,
    help="whether to write debugging info"
)

args = parser.parse_args()

data_loader = args.data_loader
basepath = args.basepath
top = args.top
bot = args.bot
patch_size = args.patch_size
stride = args.stride
scales = args.scales
k0 = args.k0
k = args.k
batch_size = args.batch_size

print("data_loader =", data_loader)
print("basepath =", basepath)
print("top =", top)
print("bot =", bot)
print("patch_size =", patch_size)
print("stride =", stride)
print("scales =", scales)
print("k0 =", k0)
print("k =", k)
print("batch_size =", batch_size)

patch_size_int = [int(x) for x in args.patch_size.split(',')]
stride_int = [int(x) for x in args.stride.split(',')]
scales_int = [int(x) for x in scales.split(',')]

if len(patch_size_int) != len(stride_int):
    print("lengths of patch_size and stride must be equal")
    exit()

data = importlib.import_module(os.path.basename(data_loader))

ttop, tbot = data.load_data(basepath, top, bot)

#calculate the flow fields

def _compute_flow(scales, patch_size, stride, prev_flows=None, pre_stride=None):
  mfc = flow_field.JAXMaskedXCorrWithStatsCalculator()
  flows = {}
  _prev = ttop #data.load_data(basepath, min_z, 0)
  prev = {s:_prev if s==0 else downscale_local_mean(_prev, (2**s,2**s)) for s in scales}
  if 0 not in scales:
    del _prev

  _curr = tbot
  curr = {s:_curr if s==0 else downscale_local_mean(_curr, (2**s,2**s)) for s in scales}
  if 0 not in scales:
    del _curr

  # The batch size is a parameter which impacts the efficiency of the computation (but
  # not its result). It has to be large enough for the computation to fully utilize the
  # available GPU capacity, but small enough so that the batch fits in GPU RAM.
  for s in scales:
      flows[s] = mfc.flow_field(prev[s], curr[s],
                                     (patch_size, patch_size),
                                     (stride, stride),
                                     batch_size = batch_size,
                                     pre_targeting_field = prev_flows[s][:2, ::] if prev_flows else None,
                                     pre_targeting_step = (pre_stride, pre_stride) if pre_stride else None)

  return flows

print(datetime.now(), 'computing flow')
fNx = _compute_flow(scales_int, patch_size_int[0], stride_int[0])
print("sum of flows = ", sum([np.nansum(np.abs(x)) for x in fNx.values()]))
for i in range(1, len(patch_size_int)):
    fNx = _compute_flow(scales_int, patch_size_int[i], stride_int[i], fNx, stride_int[i-1])
    print("sum of flows = ", sum([np.nansum(np.abs(x)) for x in fNx.values()]))

print(datetime.now(), 'cleaning flow')
fN = {}
for s in scales_int:
    flows = fNx[s][:,np.newaxis,::]

    # Pad to account for the edges of the images where there is insufficient context to estimate flow.
    pad = patch_size_int[-1] // 2 // stride_int[-1]
    flows = np.pad(flows, [[0, 0], [0, 0], [pad, pad], [pad, pad]], constant_values=np.nan)

    fN[s] = flow_utils.clean_flow(flows, min_peak_ratio=1.6, min_peak_sharpness=1.6,
                                  max_magnitude=80, max_deviation=20)

print(datetime.now(), 'reconciling flow')

from scipy import interpolate

fN_hires = {}
s_min = min(scales_int)
scale_min = 1 / (2**s_min)
boxMx = bounding_box.BoundingBox(start=(0, 0, 0),
                                 size=(fN[s_min].shape[-1], fN[s_min].shape[-2], 1))
for s in scales_int:
    if s==0:
      fN_hires[0] = fN[0]
      continue

    scale = 1 / (2**s)
    boxNx = bounding_box.BoundingBox(start=(0, 0, 0),
                                     size=(fN[s].shape[-1], fN[s].shape[-2], 1))

    print(datetime.now(), 's =', s)
    # Upsample and scale spatial components.
    resampled = map_utils.resample_map(
        fN[s], boxNx, boxMx, 1 / scale, 1 / scale_min)
    fN_hires[s] = resampled / scale

final_flow = flow_utils.reconcile_flows(tuple(fN_hires[k] for k in scales_int),
        max_gradient=0, max_deviation=20, min_patch_size=400)


# find a configuration of the imagery that is compatible with the estimated
# flow field and preserves the original geometry as much as possible.
config = mesh.IntegrationConfig(dt=0.001, gamma=0.0, k0=k0, k=k,
                                stride=(stride_int[-1], stride_int[-1]),
                                num_iters=1000, max_iters=100000,
                                stop_v_max=0.005, dt_max=1000, start_cap=0.01,
                                final_cap=10, prefer_orig_order=True)

solved = np.zeros_like(final_flow)

# also uses GPU
t0 = time.time()
solved, e_kin, num_steps = mesh.relax_mesh(solved, final_flow, config)

print("relax_mesh took", time.time() - t0, "sec")

params = 'patch'+patch_size+'.stride'+stride+'.top'+os.path.splitext(top)[0]+'.scales'+args.scales.replace(",",'')+'.k0'+str(k0)+'.k'+str(k)

if not args.debug:
    data.save_flow(final_flow, basepath, params)
    data.save_mesh(solved, basepath, params)
else:
    np.save(os.path.join(basepath, 'final_flow'+'.z'+str(top)+'.'+params+'.npy'), final_flow)
    np.save(os.path.join(basepath, 'relaxed_mesh'+'.z'+str(top)+'.'+params+'.npy'), solved)
    for s in scales_int:
        flows = fNx[s][:,np.newaxis,::]
        flows = np.pad(flows, [[0, 0], [0, 0], [pad, pad], [pad, pad]], constant_values=np.nan)
        np.save(os.path.join(basepath, 'fNx'+'.z'+str(top)+'.s'+str(s)+'.'+params+'.npy'), flows)
        np.save(os.path.join(basepath, 'fN'+'.z'+str(top)+'.s'+str(s)+'.'+params+'.npy'), fN[s])
        np.save(os.path.join(basepath, 'fN_hires'+'.z'+str(top)+'.s'+str(s)+'.'+params+'.npy'), fN_hires[s])

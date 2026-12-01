#!/usr/bin/env python

# takes a bunch of slices and aligns them

# a derivative of https://github.com/google-research/sofima/blob/main/notebooks/em_alignment.ipynb

# this first part just does the GPU intensive stuff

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

from skimage.transform import downscale_local_mean

import importlib

# Parse command line arguments
parser = argparse.ArgumentParser(
    description="computes the flow fields between a pair of slices - GPU intensive"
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
    "min_z",
    type=int,
    help="lower bound on the planes to align"
)
parser.add_argument(
    "max_z",
    type=int,
    help="upper bound on the planes to align"
)
parser.add_argument(
    "scale",
    type=int,
    help="",
)
parser.add_argument(
    "high_pass",
    type=int,
    help="",
)
parser.add_argument(
    "uniform",
    type=int,
    help="",
)
parser.add_argument(
    "threshold",
    type=int,
    help="",
)
parser.add_argument(
    "close",
    type=int,
    help="",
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
    help="how many patches to process simultaneously",
)
parser.add_argument(
    "write_metadata",
    type=int,
    help="whether to write the zarr metadata for not"
)
parser.add_argument(
    "debug",
    type=int,
    help="whether to write debugging info"
)
parser.add_argument(
    "--stack-z-range",
    default=None,
    help="optional full min_z,max_z stack range recorded in .zattrs provenance",
)

args = parser.parse_args()

data_loader = args.data_loader
basepath = args.basepath
min_z = args.min_z
max_z = args.max_z
scale = args.scale
high_pass = args.high_pass
uniform = args.uniform
threshold = args.threshold
close = args.close
patch_size = args.patch_size
stride = args.stride
scales = args.scales
k0 = args.k0
k = args.k
batch_size = args.batch_size
write_metadata = args.write_metadata

print("data_loader =", data_loader)
print("basepath =", basepath)
print("min_z =", min_z)
print("max_z =", max_z)
print("scale =", scale)
print("high_pass =", high_pass)
print("uniform =", uniform)
print("threshold =", threshold)
print("close =", close)
print("patch_size =", patch_size)
print("stride =", stride)
print("scales =", scales)
print("k0 =", k0)
print("k =", k)
print("batch_size =", batch_size)
print("write_metadata =", write_metadata)

patch_size_int = [int(x) for x in args.patch_size.split(',')]
stride_int = [int(x) for x in args.stride.split(',')]
scales_int = [int(x) for x in scales.split(',')]

if len(patch_size_int) != len(stride_int):
    print("lengths of patch_size and stride must be equal")
    exit()

data = importlib.import_module(os.path.basename(data_loader))

params = 'scale'+str(scale)+'.high_pass'+str(high_pass)+'.uniform'+str(uniform)+'.threshold'+str(threshold)+'.close'+str(close)

def _compute_flow(scales, patch_size, stride, prev_flows=None, pre_stride=None):
  mfc = flow_field.JAXMaskedXCorrWithStatsCalculator()
  flows = {s:[] for s in scales}
  _prev = data.load_data(basepath, min_z, 0)
  prev = {s:_prev if s==0 else downscale_local_mean(_prev, (2**s,2**s)) for s in scales}
  _prev_mask = data.load_mask(basepath, params, min_z)
  if _prev_mask is not None:
    _prev_mask = _prev_mask.astype(bool)
  prev_mask = {s:_prev_mask if s==0 or _prev_mask is None else _prev_mask[::2**s,::2**s] for s in scales}
  if 0 not in scales:
    del _prev
    del _prev_mask

  fs = []
  fs_mask = []
  with futures.ThreadPoolExecutor() as tpe:
    # Prefetch the next sections to memory so that we don't have to wait for them
    # to load when the GPU becomes available.
    for z in range(min_z+1, max_z+1):
      fs.append(tpe.submit(lambda z=z: data.load_data(basepath, z, 0)))
      fs_mask.append(tpe.submit(lambda z=z: data.load_mask(basepath, params, z)))

    fs = fs[::-1]
    fs_mask = fs_mask[::-1]

    for z in range(min_z+1, max_z+1):
      print(datetime.now(), 'z =', z)
      _curr = fs.pop().result()
      curr = {s:_curr if s==0 else downscale_local_mean(_curr, (2**s,2**s)) for s in scales}
      _curr_mask = fs_mask.pop().result()
      if _curr_mask is not None:
        _curr_mask = _curr_mask.astype(bool)
      curr_mask = {s:_curr_mask if s==0 or _curr_mask is None else _curr_mask[::2**s,::2**s] for s in scales}
      if 0 not in scales:
        del _curr
        del _curr_mask

      # The batch size is a parameter which impacts the efficiency of the computation (but
      # not its result). It has to be large enough for the computation to fully utilize the
      # available GPU capacity, but small enough so that the batch fits in GPU RAM.
      for s in scales:
          flows[s].append(mfc.flow_field(prev[s], curr[s],
                                         (patch_size, patch_size),
                                         (stride, stride),
                                         batch_size = batch_size,
                                         pre_mask = prev_mask[s],
                                         post_mask = curr_mask[s],
                                         mask_only_for_patch_selection=False,
                                         max_masked=0.5,
                                         pre_targeting_field = prev_flows[s][z-(min_z+1)][:2, ::] if prev_flows else None,
                                         pre_targeting_step = (pre_stride, pre_stride) if pre_stride else None))
      prev = curr
      prev_mask = curr_mask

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
    # Convert to [channels, z, y, x].
    flows = np.transpose(np.array(fNx[s]), [1, 0, 2, 3])

    # Pad to account for the edges of the images where there is insufficient context to estimate flow.
    pad = patch_size_int[-1] // 2 // stride_int[-1]
    flows = np.pad(flows, [[0, 0], [0, 0], [pad, pad], [pad, pad]], constant_values=np.nan)
    if s == min(scales_int):
        masked_nodes = np.isnan(flows[0])

    fN[s] = flow_utils.clean_flow(flows, min_peak_ratio=1.6, min_peak_sharpness=1.6,
                                  max_magnitude=80, max_deviation=20)

'''
f, ax = plt.subplots(2, 4, figsize=(16, 8))
ax[0,0].hist(flows1x[0, 0, ...][~np.isnan(flows1x[0, 0, ...])])
ax[0,1].hist(f1[0, 0, ...][~np.isnan(f1[0, 0, ...])])
ax[1,0].hist(flows2x[0, 0, ...][~np.isnan(flows2x[0, 0, ...])])
ax[1,1].hist(f2[0, 0, ...][~np.isnan(f2[0, 0, ...])])
ax[0,2].hist(flows1x[1, 0, ...][~np.isnan(flows1x[1, 0, ...])])
ax[0,3].hist(f1[1, 0, ...][~np.isnan(f1[1, 0, ...])])
ax[1,2].hist(flows2x[1, 0, ...][~np.isnan(flows2x[1, 0, ...])])
ax[1,3].hist(f2[1, 0, ...][~np.isnan(f2[1, 0, ...])])
plt.tight_layout()
plt.savefig("flows-f-hist.tif", dpi=100)
'''

'''
# Plot the horizontal component of the flow vector, before (left) and after (right) filtering
f, ax = plt.subplots(2, 4, figsize=(16, 8))
ax[0,0].imshow(flows1x[0, 0, ...], cmap=plt.cm.RdBu, vmin=-10, vmax=10)
ax[0,0].title.set_text('H flows1x')
ax[0,1].imshow(f1[0, 0, ...], cmap=plt.cm.RdBu, vmin=-10, vmax=10)
ax[0,1].title.set_text('H f1')
ax[1,0].imshow(flows2x[0, 0, ...], cmap=plt.cm.RdBu, vmin=-10, vmax=10)
ax[1,0].title.set_text('H flows2x')
ax[1,1].imshow(f2[0, 0, ...], cmap=plt.cm.RdBu, vmin=-10, vmax=10)
ax[1,1].title.set_text('H f2')
ax[0,2].imshow(flows1x[1, 0, ...], cmap=plt.cm.RdBu, vmin=-10, vmax=10)
ax[0,2].title.set_text('V flows1x')
ax[0,3].imshow(f1[1, 0, ...], cmap=plt.cm.RdBu, vmin=-10, vmax=10)
ax[0,3].title.set_text('V f1')
ax[1,2].imshow(flows2x[1, 0, ...], cmap=plt.cm.RdBu, vmin=-10, vmax=10)
ax[1,2].title.set_text('V flows2x')
ax[1,3].imshow(f2[1, 0, ...], cmap=plt.cm.RdBu, vmin=-10, vmax=10)
ax[1,3].title.set_text('V f2')
plt.tight_layout()
plt.savefig("flows-f.tif", dpi=600)
'''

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

    for z in range(fN[s].shape[1]):
      print(datetime.now(), 's =', s, ', z =', z)
      # Upsample and scale spatial components.
      resampled = map_utils.resample_map(
          fN[s][:, z:z + 1, ...],
          boxNx, boxMx, 1 / scale, 1 / scale_min)
      if s not in fN_hires:
          fN_hires[s] = np.zeros((resampled.shape[0], fN[s].shape[1], *resampled.shape[2:]))
      fN_hires[s][:, z:z + 1, ...] = resampled / scale

final_flow = flow_utils.reconcile_flows(tuple(fN_hires[k] for k in scales_int),
        max_gradient=0, max_deviation=20, min_patch_size=400)
final_flow[:, masked_nodes] = np.nan

'''
# Plot (left to right): high res. flow, upsampled low res. flow, combined flow to use for alignment.
f, ax = plt.subplots(2, 3, figsize=(7.5, 5))
ax[0,0].imshow(f1[0, 0, ...], cmap=plt.cm.RdBu, vmin=-10, vmax=10)
ax[0,0].title.set_text('H f1')
ax[0,1].imshow(f2_hires[0, 0, ...], cmap=plt.cm.RdBu, vmin=-10, vmax=10)
ax[0,1].title.set_text('H f2hi')
ax[0,2].imshow(final_flow[0, 0, ...], cmap=plt.cm.RdBu, vmin=-10, vmax=10)
ax[0,2].title.set_text('H final')
ax[1,0].imshow(f1[1, 0, ...], cmap=plt.cm.RdBu, vmin=-10, vmax=10)
ax[1,0].title.set_text('V f1')
ax[1,1].imshow(f2_hires[1, 0, ...], cmap=plt.cm.RdBu, vmin=-10, vmax=10)
ax[1,1].title.set_text('V f2hi')
ax[1,2].imshow(final_flow[1, 0, ...], cmap=plt.cm.RdBu, vmin=-10, vmax=10)
ax[1,2].title.set_text('V final')
plt.tight_layout()
plt.savefig("flows-hi-final-b.tif", dpi=300)
'''

'''
f, ax = plt.subplots(1, 2, figsize=(7.5, 5))
ax[0].imshow(f2[0, 0, 300:400, 0:100], cmap=plt.cm.RdBu, vmin=-10, vmax=10)
ax[0].title.set_text('H f2')
ax[1].imshow(f2_hires[0, 0, 600:800, 0:200], cmap=plt.cm.RdBu, vmin=-10, vmax=10)
ax[1].title.set_text('H f2hi')
plt.tight_layout()
plt.savefig("flows-f2-f2hi-d.tif", dpi=300)
'''

print(datetime.now(), 'saving flow')

mask_params = params
params = 'patch'+patch_size+'.stride'+stride+'.scales'+args.scales.replace(",",'')+'.k0'+str(k0)+'.k'+str(k)

if not args.debug:
    data.save_flow(final_flow, min_z, max_z, basepath, params, write_metadata)
    if write_metadata:
        import provenance
        z_range = [int(v) for v in args.stack_z_range.split(',')] if args.stack_z_range else [min_z, max_z]
        provenance.record_zarr_provenance(
            os.path.join(basepath, f"flow.{params}.zarr"),
            stage="N-planes-flow",
            parameters={
                "data_loader": data_loader,
                "z_range": z_range,
                "mask": {
                    "scale": args.scale,
                    "high_pass": high_pass,
                    "uniform": uniform,
                    "threshold": threshold,
                    "close": close,
                    "mask_only_for_patch_selection": False,
                    "max_masked": 0.5,
                    "preserve_masked_nans": True,
                },
                "patch_sizes": patch_size_int,
                "strides": stride_int,
                "scales": scales_int,
                "k0": k0,
                "k": k,
                "batch_size": batch_size,
                "clean_flow": {"min_peak_ratio": 1.6, "min_peak_sharpness": 1.6, "max_magnitude": 80, "max_deviation": 20},
                "reconcile_flows": {"max_gradient": 0, "max_deviation": 20, "min_patch_size": 400},
                "loader_metadata": provenance.extract_loader_metadata(data),
            },
            upstream_paths=[
                os.path.join(basepath, "stitched.s0.zarr"),
                os.path.join(basepath, f"mask.{mask_params}.zarr"),
            ],
        )
else:
    np.save(os.path.join(basepath, 'final_flow'+'.z'+str(min_z+1)+'.'+params+'.npy'), final_flow)
    for s in scales_int:
        flows = np.transpose(np.array(fNx[s]), [1, 0, 2, 3])
        flows = np.pad(flows, [[0, 0], [0, 0], [pad, pad], [pad, pad]], constant_values=np.nan)
        np.save(os.path.join(basepath, 'fNx'+'.z'+str(min_z+1)+'.s'+str(s)+'.'+params+'.npy'), flows)
        np.save(os.path.join(basepath, 'fN'+'.z'+str(min_z+1)+'.s'+str(s)+'.'+params+'.npy'), fN[s])
        np.save(os.path.join(basepath, 'fN_hires'+'.z'+str(min_z+1)+'.s'+str(s)+'.'+params+'.npy'), fN_hires[s])

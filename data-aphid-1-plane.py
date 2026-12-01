import os
import time
import requests
import re
import h5py
import numpy as np
import skimage.io as skio
import tensorstore as ts

url='http://em-services-1.int.janelia.org:8080/render-ws/v1/owner/cellmap/project/jrc_aphid_salivary_1/stack/v3_acquire'
tile_space = (2, 3)
crop = ((0,None), (0,None))
tile_id_map = [["0-0-0", "0-0-1", "0-0-2"],
               ["0-1-0", "0-1-1", "0-1-2"]]

def _get_text(req_url, retries=5):
    for attempt in range(retries):
        try:
            r = requests.get(req_url, timeout=30)
            r.raise_for_status()
            return r.text
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (2 ** attempt))

def get_tilepath(Z):
    txt = _get_text(f"{url}/zRange/{Z},{Z}/layoutFile?format=SCHEFFER")
    s = set([re.sub(r"\?.*","", s)[11:] for s in txt.split('\n')[1:-1]])
    assert len(s)==1
    return s.pop()

def load_data(planepath, scale):
    # Define the tile space. This specifies how the different tiles are distributed
    # in space, and should normally be derived from the metadata provided by the
    # microscope.
    tile_ids = np.array(tile_id_map)

    # Load tile images.
    tile_map = {}

    for y in range(tile_ids.shape[0]):
        for x in range(tile_ids.shape[1]):
            tile_id = tile_ids[y, x]
            with h5py.File(f'{planepath}', 'r') as fid:
                d = fid[f'{tile_id}/mipmap.{scale}']
                idx1 = slice(*[c//2**scale if c else c for c in crop[0]])
                idx2 = slice(*[c//2**scale if c else c for c in crop[1]])
                tile_map[(x, y)] = np.array(d[0,idx1,idx2])

    return tile_map

def save_plane(outpath, z, stitched, write_metadata, chunk_size):
    nz = int(float(_get_text(f"{url}/zValues")[1:-1].split(',')[-1]))
    za = ts.open({
        'driver': 'zarr',
        'kvstore': {"driver":"file", "path":os.path.join(outpath, 'stitched.s0.zarr')},
        'metadata': {
            "compressor": {"id":"zstd", "level":3},
            "shape": [nz,*stitched.shape],
            "chunks": [1,chunk_size,chunk_size],
            "fill_value": 0,
            'dtype': '|u1',
            'dimension_separator': '/',
        },
        'create': True,
        'open': True,
        'delete_existing': False,
        'assume_metadata': write_metadata==0,
        }).result()
    za[z,:,:] = stitched

def save_mesh(outpath, z, meshes, tile_shape_s0_yx, stride_s0, margins, write_metadata):
    from connectomics.common import bounding_box
    from sofima import map_utils

    nz = int(float(_get_text(f"{url}/zValues")[1:-1].split(',')[-1]))
    tile_keys = [(x, y) for y in range(tile_space[0]) for x in range(tile_space[1])]
    mesh_plane = np.stack([meshes[k][:, 0, :, :] for k in tile_keys], axis=0).astype('<f4')
    mesh_path = os.path.join(outpath, 'stitched-mesh.s0.zarr')
    za_mesh = ts.open({
        'driver': 'zarr',
        'kvstore': {"driver": "file", "path": mesh_path},
        'metadata': {
            "compressor": {"id": "zstd", "level": 3},
            "shape": [nz, *mesh_plane.shape],
            "chunks": [1, *mesh_plane.shape],
            "fill_value": 0,
            'dtype': '<f4',
            'dimension_separator': '/',
        },
        'create': True,
        'open': True,
        'delete_existing': False,
        'assume_metadata': write_metadata == 0,
    }).result()
    za_mesh[z, ...] = mesh_plane

    # Compute and store per-tile inverse maps (stitched canvas -> raw tile s0 coordinates)
    # matching sofima.warp.render_tiles + warp_subvolume so downstream reverse-mapping in Julia
    # requires only Zarr.jl + Interpolations.jl (no Python/SOFIMA).
    img_h, img_w = tile_shape_s0_yx
    image_box = bounding_box.BoundingBox(start=(0, 0, 0), size=(img_w, img_h, 1))
    _, _, my, mx = mesh_plane.shape
    map_box = bounding_box.BoundingBox(start=(0, 0, 0), size=(mx, my, 1))

    inv_pad_h = int(np.ceil((img_h / stride_s0 + 240) / 64)) * 64
    inv_pad_w = int(np.ceil((img_w / stride_s0 + 240) / 64)) * 64
    inv_plane = np.full((len(tile_keys), 2, inv_pad_h, inv_pad_w), np.nan, dtype='<f4')
    box_plane = np.zeros((len(tile_keys), 9), dtype='<i4')

    for t_idx, (tile_x, tile_y) in enumerate(tile_keys):
        coord_map = meshes[(tile_x, tile_y)]
        tg_box = map_utils.outer_box(coord_map, map_box, stride_s0)
        tg_box = tg_box.adjusted_by(start=(-1, -1, 0), end=(1, 1, 0))
        inv_map = map_utils.invert_map(coord_map, map_box, tg_box, stride_s0)
        inv_map = map_utils.fill_missing(inv_map, extrapolate=True)

        abs_map = map_utils.to_absolute(inv_map, stride_s0)
        abs_map += (tg_box.start[:2] * stride_s0 - image_box.start[:2]).reshape(2, 1, 1, 1)

        h_val, w_val = abs_map.shape[2], abs_map.shape[3]
        assert h_val <= inv_pad_h and w_val <= inv_pad_w, (
            f"Tile {(tile_x, tile_y)} invmap {(h_val, w_val)} exceeds pad {(inv_pad_h, inv_pad_w)}"
        )
        inv_plane[t_idx, :, :h_val, :w_val] = abs_map[:, 0, :, :].astype('<f4')

        x0_grid = img_w * tile_x + int(tg_box.start[0]) * stride_s0
        y0_grid = img_h * tile_y + int(tg_box.start[1]) * stride_s0
        box_plane[t_idx, :] = [
            x0_grid, y0_grid, w_val, h_val, stride_s0,
            margins[0], margins[1], margins[2], margins[3],
        ]

    inv_path = os.path.join(outpath, 'stitched-invmap.s0.zarr')
    za_inv = ts.open({
        'driver': 'zarr',
        'kvstore': {"driver": "file", "path": inv_path},
        'metadata': {
            "compressor": {"id": "zstd", "level": 3},
            "shape": [nz, *inv_plane.shape],
            "chunks": [1, *inv_plane.shape],
            "fill_value": "NaN",
            'dtype': '<f4',
            'dimension_separator': '/',
        },
        'create': True,
        'open': True,
        'delete_existing': False,
        'assume_metadata': write_metadata == 0,
    }).result()
    za_inv[z, ...] = inv_plane

    box_path = os.path.join(outpath, 'stitched-invmap-box.s0.zarr')
    za_box = ts.open({
        'driver': 'zarr',
        'kvstore': {"driver": "file", "path": box_path},
        'metadata': {
            "compressor": {"id": "zstd", "level": 3},
            "shape": [nz, *box_plane.shape],
            "chunks": [1, *box_plane.shape],
            "fill_value": 0,
            'dtype': '<i4',
            'dimension_separator': '/',
        },
        'create': True,
        'open': True,
        'delete_existing': False,
        'assume_metadata': write_metadata == 0,
    }).result()
    za_box[z, ...] = box_plane

    if write_metadata:
        import provenance
        attrs = {
            "axes_mesh": ["z", "tile", "c_xy", "y", "x"],
            "axes_invmap": ["z", "tile", "c_raw_xy", "y_grid", "x_grid"],
            "tile_keys_xy": [list(k) for k in tile_keys],
            "tile_ids": [tile_id_map[y][x] for (x, y) in tile_keys],
            "tile_shape_s0_yx": list(tile_shape_s0_yx),
            "box_columns": [
                "x0_grid", "y0_grid", "w_valid", "h_valid", "stride_s0",
                "margin_top", "margin_bottom", "margin_left", "margin_right",
            ],
            "crop_s0": [[c for c in crop[0]], [c for c in crop[1]]],
            "render_url": url,
        }
        for p in (mesh_path, inv_path):
            existing = provenance.read_zattrs(p)
            existing.update(attrs)
            provenance.write_zattrs_atomic(p, existing)

def save_tiles(outpath, planepath, stitched, maxdim):
    planename = os.path.basename(planepath)
    padded_array = np.zeros(maxdim, dtype=np.uint8)
    for k in stitched.keys():
        padded_array[:,:] = 0
        sh = stitched[k].shape
        padded_array[:sh[0],:sh[1]] = stitched[k]
        x = list(k)
        x.reverse()
        x = [0]+x
        skio.imsave(f'{outpath}/{planename}-{x}.tif'.replace(" ",""), padded_array)

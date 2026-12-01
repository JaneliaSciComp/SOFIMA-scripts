using ArgParse, Zarr, Interpolations, StaticArrays, JSON

const TILE_IDS = ["0-0-0", "0-0-1", "0-0-2", "0-1-0", "0-1-1", "0-1-2"]
const TILE_KEYS_XY = [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)]

"""
    reverse_map_point(x_s0, y_s0, z_0based, curr_size_xy, invmap_align, invmap_stitch, box_stitch;
                      stride_align=32, tile_size_yx=(8250, 7042))

Maps a 0-based `(x_s0, y_s0, z_0based)` point in the final aligned `s0` Zarr:
  1. Through Step 2 `invmap_align` (`invmapX` or `invmap`, using the exact `BSpline(Linear())`
     + `sx, sy` logic from `N-planes-warp.jl` + `warp.jl`) to 0-based `(x_stitched, y_stitched)`
     in `stitched.s0.zarr`.
  2. Through Step 1 `invmap_stitch` + `box_stitch` (reverse painter's order across tiles 6:-1:1)
     to 0-based `(tile_id, x_raw, y_raw)` in the raw unstitched MultiSEM HDF5 tile.
"""
function reverse_map_point(x_s0::Real, y_s0::Real, z_0based::Int,
                           curr_size_xy::Tuple{Int,Int},
                           invmap_align, invmap_stitch, box_stitch;
                           stride_align::Int=32,
                           tile_size_yx::Tuple{Int,Int}=(8250, 7042))
    z_jl = z_0based + 1

    # Step 2: final aligned s0 -> stitched.s0 (exact mirror of N-planes-warp.jl + warp.jl)
    sx = range(0, step=stride_align, length=size(invmap_align, 1))
    sy = range(0, step=stride_align, length=size(invmap_align, 2))
    inv_x = Float32.(invmap_align[:, :, z_jl, 1])
    inv_y = Float32.(invmap_align[:, :, z_jl, 2])
    itpx2 = extrapolate(scale(interpolate(inv_x, BSpline(Linear())), sx, sy), NaN32)
    itpy2 = extrapolate(scale(interpolate(inv_y, BSpline(Linear())), sx, sy), NaN32)

    p1, p2 = Float64(x_s0) + 1.0, Float64(y_s0) + 1.0  # 1-based target pixel as in warp.jl
    dx::Float32 = itpx2(p1, p2)
    dy::Float32 = itpy2(p1, p2)
    x_stitched = Float64(x_s0) + dx
    y_stitched = Float64(y_s0) + dy

    # Step 1: stitched.s0 -> raw unstitched tile (0-based x_raw, y_raw)
    img_h, img_w = tile_size_yx
    box_z = box_stitch[:, :, z_jl]  # Zarr.jl reverses [nz, 6, 9] -> (9, 6, nz)
    inv1_z = invmap_stitch[:, :, :, :, z_jl]  # [nz, 6, 2, H_pad, W_pad] -> (W_pad, H_pad, 2, 6, nz)

    chosen = nothing
    for t in 6:-1:1
        x0, y0, w, h, st, mt, mb, ml, mr = Int.(box_z[:, t])
        st <= 0 && error("Uninitialized stitched-invmap-box at z=$z_0based")
        # render_tiles out_box spans [x0 + st, x0 + (w - 1)*st)
        if (x0 + st <= x_stitched < x0 + (w - 1) * st) && (y0 + st <= y_stitched < y0 + (h - 1) * st)
            gx = range(x0, step=st, length=w)
            gy = range(y0, step=st, length=h)
            itpx1 = extrapolate(scale(interpolate(inv1_z[1:w, 1:h, 1, t], BSpline(Linear())), gx, gy), NaN32)
            itpy1 = extrapolate(scale(interpolate(inv1_z[1:w, 1:h, 2, t], BSpline(Linear())), gx, gy), NaN32)
            x_raw = Float64(itpx1(x_stitched, y_stitched))
            y_raw = Float64(itpy1(x_stitched, y_stitched))
            if (ml <= x_raw < img_w - (mr + 1)) && (mt <= y_raw < img_h - (mb + 1))
                chosen = Dict(
                    "tile_index" => t,
                    "tile_id" => TILE_IDS[t],
                    "tile_xy" => collect(TILE_KEYS_XY[t]),
                    "x_raw" => x_raw,
                    "y_raw" => y_raw,
                )
                break
            end
        end
    end

    return Dict(
        "z" => z_0based,
        "final_s0_xy" => [Float64(x_s0), Float64(y_s0)],
        "stitched_s0_xy" => [x_stitched, y_stitched],
        "raw_tile" => chosen,
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    s = ArgParseSettings()
    @add_arg_table! s begin
        "--align-basepath"
            required = true
        "--stitch-basepath"
            required = true
        "--params"
            default = "patch256,128,64.stride64,32,16.scales12.k00.01.k0.1"
        "--level"
            arg_type = Int
            default = 0
        "points"
            nargs = '+'
            help = "0-based points formatted as x,y,z (Neuroglancer order)"
    end
    args = parse_args(ARGS, s)
    curr = zopen(joinpath(args["stitch-basepath"], "stitched.s0.zarr"))
    invx_path = joinpath(args["align-basepath"], string("invmapX.", args["params"], ".zarr"))
    inv_path = isdir(invx_path) ? invx_path : joinpath(args["align-basepath"], string("invmap.", args["params"], ".zarr"))
    inv2 = zopen(inv_path)
    inv1 = zopen(joinpath(args["stitch-basepath"], "stitched-invmap.s0.zarr"))
    box1 = zopen(joinpath(args["stitch-basepath"], "stitched-invmap-box.s0.zarr"))

    scale_f = 2 ^ args["level"]
    trans = scale_f / 2.0 - 0.5
    out = []
    for pstr in args["points"]
        px, py, pz = parse.(Float64, split(pstr, ","))
        xs0 = px * scale_f + trans
        ys0 = py * scale_f + trans
        zs0 = round(Int, pz * scale_f + trans)
        push!(out, reverse_map_point(xs0, ys0, zs0, (size(curr, 1), size(curr, 2)), inv2, inv1, box1))
    end
    println(JSON.json(out, 2))
end

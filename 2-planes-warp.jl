# bsub -Phess -n8 -Is /bin/zsh
# julia +1.12 --project=. -t auto ./2-planes-warp.jl data-hess-2-planes.jl /nrs/hess/data/hess_wafers_60_61/export/zarr_datasets/surface-align/run_20251219_110000/pass03-scale2/s3.patch160.stride8.jl flat-w61_serial_080_to_089-w61_s080_r00-top-face.zarr flat-w61_serial_070_to_079-w61_s079_r00-bot-face.zarr 160 8 1024

using ArgParse, UnPack, DiskArrays, OffsetArrays

s = ArgParseSettings()
@add_arg_table! s begin
    "data_loader"
        help = "Data loader module name, e.g., data-test-2-planes"
        required = true
    "basepath"
        help = "filepath to stitched planes"
        required = true
    "top"
        help = "filename of top of one slab"
        required = true
    "bot"
        help = "filename of bottom of an adjacent slab"
        required = true
    "patch_size"
        arg_type=String
        help="Side length of (square) patch for processing (in pixels, e.g., 32)"
    "stride"
        arg_type=String
        help="Distance of adjacent patches (in pixels, e.g., 8)"
    "scales"
        help="the spatial resolutions to use when computing the flow field"
    "k0"
        arg_type=Float64
        help="spring constant for inter-section springs"
    "k"
        arg_type=Float64
        help="spring constant for intra-section springs"
    "chunk"
        arg_type=Int
        help="of the zarr output"
end

const args = parse_args(ARGS, s)
for (arg,val) in args
    println("$arg => $val")
end

@unpack chunk = args

const min_z1 = 2  # python is 0 offset
const max_z1 = 2

include(args["data_loader"])

const params = string("patch", args["patch_size"], ".stride", args["stride"], ".top", splitext(args["top"])[1], ".scales", replace(args["scales"], ","=>""), ".k0", args["k0"], ".k", args["k"])

const invmap = OffsetArray(Float32.(load_invmap(args["basepath"], params)), 0, 0, 1, 0);

const top, bot = load_data(args["basepath"], args["top"], args["bot"])

const acs = DiskArrays.approx_chunksize(DiskArrays.eachchunk(bot))
const cbot = DiskArrays.cache(bot, maxsize=9*acs[1]*acs[2]*sizeof(eltype(bot)))

const stride_int_min = parse.(Int, split(args["stride"],','))[end]

const sx = range(0, size(bot,1)-1, step=stride_int_min)
const sy = range(0, size(bot,2)-1, step=stride_int_min)

const warped = open_warp((size(bot)...,2), args["chunk"], 2, args["basepath"], params)
include(joinpath(@__DIR__, "provenance.jl"))
record_zarr_provenance(
    joinpath(args["basepath"], string("warped.", params, ".zarr")),
    "2-planes-warp",
    Dict{String,Any}(
        "data_loader" => args["data_loader"],
        "top" => args["top"],
        "bot" => args["bot"],
        "patch_sizes" => parse.(Int, split(args["patch_size"], ',')),
        "strides" => parse.(Int, split(args["stride"], ',')),
        "scales" => parse.(Int, split(args["scales"], ',')),
        "stride_int_min" => stride_int_min,
        "k0" => args["k0"],
        "k" => args["k"],
        "chunk" => args["chunk"],
    );
    upstream_paths=[
        joinpath(args["basepath"], args["top"]),
        joinpath(args["basepath"], args["bot"]),
        joinpath(args["basepath"], string("invmap.", params, ".zarr")),
    ],
)

include("warp.jl")

warped[:,:,1] = top[:,:]

otop = OffsetArray(reshape(cbot, size(cbot)..., 1), 0, 0, 1)
warp_slab(warped, otop, 2:2)

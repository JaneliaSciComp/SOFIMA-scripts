#!/usr/bin/env julia
# Copies one or more 0-based Z planes from a source Zarr into a destination Zarr
# and propagates .zattrs["provenance"] from source to destination.
#
# Usage:
#   julia +1.12 --project=. ./copy-z-plane.jl <src_zarr> <dst_zarr> <z_0based> [<z_0based> ...]

using ArgParse, Zarr
include(joinpath(@__DIR__, "provenance.jl"))

function parse_cli()
    s = ArgParseSettings(
        description="Copy 0-based Z plane(s) between Zarr arrays and propagate .zattrs provenance."
    )
    @add_arg_table! s begin
        "--allow-dirty"
            help = "Allow running when git working tree has uncommitted edits"
            action = :store_true
        "src_zarr"
            help = "Source Zarr array path (e.g. /path/to/override/stitched.s0.zarr)"
            required = true
        "dst_zarr"
            help = "Destination Zarr array path (e.g. /path/to/final/stitched.s0.zarr)"
            required = true
        "z_0based"
            help = "One or more 0-based Z slice indices (Neuroglancer Z coordinates)"
            arg_type = Int
            nargs = '+'
            required = true
    end
    return parse_args(ARGS, s)
end

function main()
    args = parse_cli()
    if !args["allow-dirty"]
        check_git_clean()
    end

    src_path = abspath(args["src_zarr"])
    dst_path = abspath(args["dst_zarr"])
    zs_0based = args["z_0based"]

    src = zopen(src_path)
    dst = zopen(dst_path, "w")

    nx = min(size(dst, 1), size(src, 1))
    ny = min(size(dst, 2), size(src, 2))
    fv = dst.metadata.fill_value === nothing ? zero(eltype(dst)) : eltype(dst)(dst.metadata.fill_value)

    for z0 in zs_0based
        z_jl = z0 + 1  # Julia Zarr indexing is 1-based
        plane_out = fill(fv, size(dst, 1), size(dst, 2))
        plane_out[1:nx, 1:ny] = src[1:nx, 1:ny, z_jl]
        dst[:, :, z_jl] = plane_out
        println("Copied 0-based z=", z0, " (Julia index ", z_jl, ") from ", src_path, " -> ", dst_path)
    end

    src_attrs = read_zattrs(src_path)
    src_prov = get(src_attrs, "provenance", nothing)
    extra = src_prov === nothing ? Dict{String,Any}() : Dict{String,Any}("source_provenance" => src_prov)

    record_zarr_provenance(
        dst_path,
        "copy-z-plane",
        Dict{String,Any}(
            "src_zarr" => src_path,
            "dst_zarr" => dst_path,
            "z_0based" => zs_0based,
        );
        extra_run_fields=extra,
    )
end

main()

using ArgParse, Zarr, JSON

function list_chunk_relpaths(zarr_dir::String, z_chunks::Union{Nothing,Vector{Int}})
    relpaths = String[]
    roots = if z_chunks !== nothing
        string.(z_chunks)
    else
        filter(d -> !startswith(d, ".") && isdir(joinpath(zarr_dir, d)), readdir(zarr_dir))
    end
    for zc in sort(roots)
        zdir = joinpath(zarr_dir, zc)
        isdir(zdir) || continue
        for (root, _, files) in walkdir(zdir)
            for fn in files
                startswith(fn, ".") && continue
                push!(relpaths, relpath(joinpath(root, fn), zarr_dir))
            end
        end
    end
    sort!(relpaths)
    return relpaths
end

function main()
    s = ArgParseSettings()
    @add_arg_table! s begin
        "ref_zarr"
            help = "Reference Zarr array path (e.g. .../multiscale.zarr/s0)"
            required = true
        "cand_zarr"
            help = "Candidate Zarr array path (e.g. .../warped.zarr)"
            required = true
        "--z-chunks"
            help = "Optional comma-separated 0-based Z-chunk dirs to check (e.g. 161)"
            default = ""
        "--z-range"
            help = "Optional 0-based minz,maxz inclusive filter when checking raw-differing chunks"
            default = ""
        "--decompress-all"
            help = "Also decompress and compare chunks even when compressed Zstd files are byte-identical"
            action = :store_true
    end
    args = parse_args(ARGS, s)
    ref_dir = args["ref_zarr"]
    cand_dir = args["cand_zarr"]

    meta_ref = JSON.parsefile(joinpath(ref_dir, ".zarray"))
    meta_cand = JSON.parsefile(joinpath(cand_dir, ".zarray"))
    meta_eq = (meta_ref == meta_cand)
    println("Metadata (.zarray) equal: ", meta_eq)
    if !meta_eq
        println("  REF : ", meta_ref)
        println("  CAND: ", meta_cand)
    end
    flush(stdout)

    z_chunks = isempty(args["z-chunks"]) ? nothing : parse.(Int, split(args["z-chunks"], ","))
    ref_files = list_chunk_relpaths(ref_dir, z_chunks)
    cand_files = list_chunk_relpaths(cand_dir, z_chunks)

    ref_set = Set(ref_files)
    cand_set = Set(cand_files)
    only_ref = sort!(collect(setdiff(ref_set, cand_set)))
    only_cand = sort!(collect(setdiff(cand_set, ref_set)))
    common = sort!(collect(intersect(ref_set, cand_set)))

    println("Chunk files — ref: $(length(ref_files)), cand: $(length(cand_files)), common: $(length(common)), only_ref: $(length(only_ref)), only_cand: $(length(only_cand))")
    !isempty(only_ref) && println("  Sample only_ref: ", first(only_ref, min(10, length(only_ref))))
    !isempty(only_cand) && println("  Sample only_cand: ", first(only_cand, min(10, length(only_cand))))
    flush(stdout)

    same_flags = Vector{Bool}(undef, length(common))
    bytes_checked = Vector{Int}(undef, length(common))
    Threads.@threads for i in eachindex(common)
        rel = common[i]
        b1 = read(joinpath(ref_dir, rel))
        b2 = read(joinpath(cand_dir, rel))
        same_flags[i] = (b1 == b2)
        bytes_checked[i] = length(b1)
    end

    raw_eq_count = count(same_flags)
    raw_diff_rels = [common[i] for i in eachindex(common) if !same_flags[i]]
    println("Compressed Zstd chunk files byte-identical: $raw_eq_count / $(length(common)) ($(round(sum(bytes_checked)/1e6, digits=2)) MB)")
    !isempty(raw_diff_rels) && println("  Sample differing compressed chunks: ", first(raw_diff_rels, min(5, length(raw_diff_rels))))
    flush(stdout)

    to_check = args["decompress-all"] ? common : raw_diff_rels
    voxel_mismatches = 0
    max_abs_diff = 0

    if !isempty(to_check)
        za_ref = zopen(ref_dir)
        za_cand = zopen(cand_dir)
        cz, cy, cx = Int.(meta_ref["chunks"])
        z_filter = isempty(args["z-range"]) ? nothing : parse.(Int, split(args["z-range"], ","))

        nt = Threads.nthreads()
        per_mm = zeros(Int, length(to_check))
        per_md = zeros(Int, length(to_check))
        Threads.@threads for idx in eachindex(to_check)
            rel = to_check[idx]
            iz, iy, ix = parse.(Int, split(rel, "/"))
            rx = (ix * cx + 1):min(size(za_ref, 1), (ix + 1) * cx)
            ry = (iy * cy + 1):min(size(za_ref, 2), (iy + 1) * cy)
            rz_full = (iz * cz + 1):min(size(za_ref, 3), (iz + 1) * cz)
            rz = if z_filter === nothing
                rz_full
            else
                max(first(rz_full), z_filter[1] + 1):min(last(rz_full), z_filter[2] + 1)
            end
            isempty(rz) && continue
            a = za_ref[rx, ry, rz]
            b = za_cand[rx, ry, rz]
            if a != b
                per_mm[idx] = count(a .!= b)
                per_md[idx] = maximum(abs.(Int16.(a) .- Int16.(b)))
            end
        end
        voxel_mismatches = sum(per_mm)
        max_abs_diff = isempty(per_md) ? 0 : maximum(per_md)
        println("Decompressed check on $(length(to_check)) chunks: voxel_mismatches=$voxel_mismatches, max_abs_diff=$max_abs_diff")
        flush(stdout)
    end

    ok = meta_eq && isempty(only_ref) && isempty(only_cand) && (voxel_mismatches == 0)
    println("VERIFICATION RESULT: ", ok ? "PASS (compressed_byte_identical=$(isempty(raw_diff_rels)))" : "FAIL")
    flush(stdout)
    exit(ok ? 0 : 1)
end

main()

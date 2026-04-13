using Zarr, NPZ, PyTensorStore

n5path = "/nrs/cellmap/data/jrc_velella-b8-1/jrc_velella-b8-1.n5/render/jrc_velella_b8_1/v5_acquire_align___20260404_155653/s0"

function load_data(_, top, bot)
    top_int = parse(Int,top)
    bot_int = parse(Int,bot)

    d = Dict(
        "driver" => "n5",
        "kvstore" => Dict(
            "driver" => "file",
            "path" => n5path,
        ),
        "open" => true,
    )
    n5 = PyTensorStore.open(d).result()

    chunks = reverse(PyTensorStore.pyconvert(Vector{Int},
                     parent(n5).chunk_layout.read_chunk.shape))

    z = zcreate(UInt8, size(n5)...;
                path=tempname("/dev/shm")*".zarr",
                chunks=tuple(chunks...),
                fill_value=0,
                compressor=Zarr.ZstdCompressor(level=3),
                dimension_separator='/')
    z[:,:,top_int] = n5[:,:,top_int].read().result()
    z[:,:,bot_int] = n5[:,:,bot_int].read().result()

    return z[:,:,top_int], z[:,:,bot_int]
end

load_invmap(basepath, params) = zopen(joinpath(basepath, string("invmap.",params,".zarr")))

open_warp(shape, chunkxy, chunkz, basepath, params) =
        zcreate(UInt8, shape...;
                path=joinpath(basepath, string("warped.",params,".zarr")),
                chunks=(chunkxy,chunkxy,chunkz),
                fill_value=0,
                compressor=Zarr.ZstdCompressor(level=3),
                dimension_separator='/')

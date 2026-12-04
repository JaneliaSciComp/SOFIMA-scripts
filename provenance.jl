using Dates, JSON

const _PROV_REPO_ROOT = @__DIR__
const _JL_KEY_DEPS = (
    "Zarr",
    "CodecZstd",
    "Interpolations",
    "ImageTransformations",
    "DiskArrays",
    "OffsetArrays",
    "StaticArrays",
    "Morton",
    "PyTensorStore",
    "HDF5",
)

function _git_cmd(repo_dir::AbstractString, args::AbstractString...)
    cmd = `git -C $repo_dir $args`
    out = IOBuffer()
    err = IOBuffer()
    proc = run(pipeline(ignorestatus(cmd), stdout=out, stderr=err))
    return proc.exitcode, strip(String(take!(out))), strip(String(take!(err)))
end

function collect_git_info(repo_root::AbstractString=_PROV_REPO_ROOT)
    info = Dict{String,Any}()
    # only this repository: the Julia stages do not use sofima or connectomics, and the Python stages
    # upstream of them record which sofima they imported
    for (name, path) in (("SOFIMA-scripts", repo_root),)
        isdir(path) || continue
        rc, inside, _ = _git_cmd(path, "rev-parse", "--is-inside-work-tree")
        (rc == 0 && inside == "true") || continue
        _, commit, _ = _git_cmd(path, "rev-parse", "HEAD")
        _, branch, _ = _git_cmd(path, "rev-parse", "--abbrev-ref", "HEAD")
        rc_rem, remote, _ = _git_cmd(path, "remote", "get-url", "origin")
        if rc_rem != 0
            _, rems, _ = _git_cmd(path, "remote")
            first_rem = isempty(rems) ? "" : first(split(rems, '\n'))
            remote = isempty(first_rem) ? "" : _git_cmd(path, "remote", "get-url", first_rem)[2]
        end
        _, status, _ = _git_cmd(path, "status", "--porcelain", "--untracked-files=no")
        info[name] = Dict{String,Any}(
            "remote" => isempty(remote) ? nothing : remote,
            "branch" => isempty(branch) ? nothing : branch,
            "commit" => isempty(commit) ? nothing : commit,
            "dirty"  => !isempty(status),
        )
    end
    return info
end

function check_git_clean(; loader_names=String[], repo_root::AbstractString=_PROV_REPO_ROOT)
    get(ENV, "ALLOW_DIRTY_GIT", "") == "1" && return nothing
    errors = String[]
    # only this repository: the Julia stages do not use sofima or connectomics, and the Python stages
    # upstream of them record which sofima they imported
    for (name, path) in (("SOFIMA-scripts", repo_root),)
        isdir(path) || continue
        rc, status, err = _git_cmd(path, "status", "--porcelain", "--untracked-files=no")
        if rc != 0
            push!(errors, "  [$name] ($path): not a valid git worktree ($err)")
        elseif !isempty(status)
            indented = join(["    " * l for l in split(status, '\n')], "\n")
            push!(errors, "  [$name] ($path) has uncommitted changes:\n$indented")
        end
    end
    for loader in loader_names
        base = basename(loader)
        stem = splitext(base)[1]
        cands = occursin('.', base) ? [base] : ["$stem.py", "$stem.jl", "$stem.sh"]
        for rel in cands
            full = joinpath(repo_root, rel)
            if isfile(full)
                rc, _, _ = _git_cmd(repo_root, "ls-files", "--error-unmatch", rel)
                rc != 0 && push!(errors, "  [SOFIMA-scripts] data loader file '$rel' is untracked in git")
            end
        end
    end
    if !isempty(errors)
        error(
            "Refusing to run with dirty or untracked git state:\n" *
            join(errors, "\n") *
            "\nCommit or stash your changes first (or set ALLOW_DIRTY_GIT=1 for throwaway tests)."
        )
    end
    return nothing
end

function collect_julia_environment(repo_root::AbstractString=_PROV_REPO_ROOT)
    pkgs = Dict{String,Any}()
    manifest_candidates = (
        Base.active_project() === nothing ? "" : joinpath(dirname(Base.active_project()), "Manifest.toml"),
        joinpath(repo_root, "Manifest.toml"),
    )
    for mf in manifest_candidates
        if !isempty(mf) && isfile(mf)
            parsed = Base.TOML.parsefile(mf)
            deps = get(parsed, "deps", Dict{String,Any}())
            for name in _JL_KEY_DEPS
                if haskey(deps, name) && !isempty(deps[name])
                    entry = first(deps[name])
                    haskey(entry, "version") && (pkgs[name] = entry["version"])
                end
            end
            break
        end
    end
    return Dict{String,Any}(
        "runtime" => "julia",
        "julia" => string(VERSION),
        "packages" => pkgs,
    )
end

function read_zattrs(zarr_path::AbstractString)
    f = joinpath(zarr_path, ".zattrs")
    return isfile(f) ? JSON.parsefile(f) : Dict{String,Any}()
end

function write_zattrs_atomic(zarr_path::AbstractString, attrs::AbstractDict)
    mkpath(zarr_path)
    target = joinpath(zarr_path, ".zattrs")
    tmp_path, io = mktemp(zarr_path)
    try
        JSON.print(io, attrs, 2)
        println(io)
        close(io)
        mv(tmp_path, target; force=true)
    catch
        isopen(io) && close(io)
        isfile(tmp_path) && rm(tmp_path; force=true)
        rethrow()
    end
end

function record_zarr_provenance(
    zarr_path::AbstractString,
    stage::AbstractString,
    parameters::AbstractDict;
    upstream_paths=AbstractString[],
    command=nothing,
    extra_run_fields::AbstractDict=Dict{String,Any}(),
)
    zarr_abs = abspath(zarr_path)
    attrs = read_zattrs(zarr_abs)
    prov = get(attrs, "provenance", nothing)
    if !(prov isa AbstractDict)
        prov = Dict{String,Any}("schema_version" => "1.0", "upstream" => Dict{String,Any}(), "runs" => Any[])
    end
    get!(prov, "schema_version", "1.0")
    upstream = get!(prov, "upstream", Dict{String,Any}())
    runs = get!(prov, "runs", Any[])

    for up in upstream_paths
        isempty(up) && continue
        up_abs = abspath(up)
        isdir(up_abs) || continue
        up_attrs = read_zattrs(up_abs)
        up_prov = get(up_attrs, "provenance", nothing)
        if up_prov isa AbstractDict
            for (k, v) in get(up_prov, "upstream", Dict{String,Any}())
                get!(upstream, k, v)
            end
            up_key = basename(normpath(up_abs))
            upstream[up_key] = Dict{String,Any}(
                "path" => up_abs,
                "runs" => get(up_prov, "runs", Any[]),
            )
        end
    end

    cmd_vec = command !== nothing ? collect(String, command) : vcat([PROGRAM_FILE], ARGS)
    run_entry = Dict{String,Any}(
        "stage" => stage,
        "timestamp" => Dates.format(now(), dateformat"yyyy-mm-ddTHH:MM:SS"),
        "command" => cmd_vec,
        "parameters" => parameters,
        "git" => collect_git_info(),
        "environment" => collect_julia_environment(),
    )
    for (k, v) in extra_run_fields
        run_entry[string(k)] = v
    end

    push!(runs, run_entry)
    attrs["provenance"] = prov
    write_zattrs_atomic(zarr_abs, attrs)
    return attrs
end

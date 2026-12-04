#!/usr/bin/env python3
"""Git cleanliness checks and Zarr .zattrs provenance recording for SOFIMA pipelines."""

import datetime
import importlib.metadata
import importlib.util
import json
import os
import platform
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
_PY_PACKAGES = (
    ("jax", "jax"),
    ("jaxlib", "jaxlib"),
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("scikit-image", "scikit-image"),
    ("opencv", "opencv-python"),
    ("tensorstore", "tensorstore"),
    ("h5py", "h5py"),
    ("connectomics", "connectomics"),
    ("sofima", "sofima"),
)


def _git(repo_dir, *args):
    res = subprocess.run(
        ["git", "-C", repo_dir, *args],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.returncode, res.stdout.strip(), res.stderr.strip()


def _git_repo_info(path):
    """Remote, branch, commit and dirty flag of the git worktree at `path` (None if it is not one)."""
    if not os.path.isdir(path):
        return None
    rc, inside, _ = _git(path, "rev-parse", "--is-inside-work-tree")
    if rc != 0 or inside != "true":
        return None
    _, commit, _ = _git(path, "rev-parse", "HEAD")
    _, branch, _ = _git(path, "rev-parse", "--abbrev-ref", "HEAD")
    # prefer the branch's upstream, then a remote that already has this commit (a fork is often not
    # called "origin"), then "origin", then whatever remote there is
    remote_name = ""
    rc_up, upstream, _ = _git(path, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}")
    if rc_up == 0 and "/" in upstream:
        remote_name = upstream.split("/", 1)[0]
    if not remote_name:
        _, refs, _ = _git(path, "for-each-ref", "--contains", "HEAD", "--format=%(refname:short)", "refs/remotes")
        names = [r.split("/", 1)[0] for r in refs.splitlines() if "/" in r]
        if names:
            remote_name = "origin" if "origin" in names else names[0]
    if not remote_name:
        _, remotes_out, _ = _git(path, "remote")
        names = remotes_out.splitlines()
        remote_name = "origin" if "origin" in names else (names[0] if names else "")
    remote = _git(path, "remote", "get-url", remote_name)[1] if remote_name else ""
    _, status, _ = _git(path, "status", "--porcelain", "--untracked-files=no")
    return {
        "remote": remote or None,
        "branch": branch or None,
        "commit": commit or None,
        "dirty": bool(status),
    }


def locate_sofima():
    """Find the `sofima` that this interpreter imports, without importing it.

    Returns `(kind, info)`:
      - `("git", {...})`  it is imported from a git checkout (e.g. `pip install -e`); `info` is that
                          checkout's remote / branch / commit / dirty state plus its `path`
      - `("pip", {...})`  it was installed by pip from a git URL; `info` holds the URL and the commit pip
                          recorded (`commit` is None if pip recorded none, e.g. an install from PyPI)
      - `(None, None)`    `sofima` is not importable
    """
    try:
        spec = importlib.util.find_spec("sofima")
    except (ImportError, ValueError):
        spec = None
    if spec is None:
        return None, None
    locations = list(spec.submodule_search_locations or [])
    pkg_dir = locations[0] if locations else os.path.dirname(spec.origin or "")
    rc, top, _ = _git(pkg_dir, "rev-parse", "--show-toplevel")
    if rc == 0 and top:
        # the package must be tracked by that repository, not merely sit inside some other worktree
        rel = os.path.relpath(os.path.join(os.path.realpath(pkg_dir), "__init__.py"), os.path.realpath(top))
        if _git(top, "ls-files", "--error-unmatch", rel)[0] == 0:
            info = _git_repo_info(top)
            if info is not None:
                info["path"] = top
                return "git", info
    info = {"remote": None, "branch": None, "commit": None, "dirty": False, "path": pkg_dir}
    try:
        dist = importlib.metadata.distribution("sofima")
        info["version"] = dist.version
        direct_url = json.loads(dist.read_text("direct_url.json") or "{}")
        vcs = direct_url.get("vcs_info", {})
        info["remote"] = direct_url.get("url")
        info["branch"] = vcs.get("requested_revision")
        info["commit"] = vcs.get("commit_id")
    except (importlib.metadata.PackageNotFoundError, ValueError):
        pass
    return "pip", info


def collect_git_info(repo_root=REPO_ROOT):
    info = {}
    scripts = _git_repo_info(repo_root)
    if scripts is not None:
        info["SOFIMA-scripts"] = scripts
    _, sofima = locate_sofima()
    if sofima is not None:
        info["sofima"] = sofima
    return info


def check_git_clean(loader_names=(), repo_root=REPO_ROOT):
    if os.environ.get("ALLOW_DIRTY_GIT") == "1":
        return
    errors = []
    repos = [("SOFIMA-scripts", repo_root)]
    kind, sofima = locate_sofima()
    if kind == "git":
        repos.append(("sofima", sofima["path"]))
    elif kind is None:
        errors.append(f"  [sofima] cannot be imported by {sys.executable}; run this check inside the pipeline's conda environment")
    elif not sofima.get("commit"):
        errors.append(
            f"  [sofima] ({sofima['path']}): cannot tell which commit is installed; "
            "install it with pip from a git URL, or with `pip install -e` from a git checkout"
        )
    for name, path in repos:
        rc, status, err = _git(path, "status", "--porcelain", "--untracked-files=no")
        if rc != 0:
            errors.append(f"  [{name}] ({path}): not a valid git worktree ({err})")
        elif status:
            indented = "\n".join(f"    {line}" for line in status.splitlines())
            errors.append(f"  [{name}] ({path}) has uncommitted changes:\n{indented}")

    for loader in loader_names:
        base = os.path.basename(loader)
        stem = os.path.splitext(base)[0]
        candidates = [base] if "." in base else [f"{stem}.py", f"{stem}.jl", f"{stem}.sh"]
        for rel in candidates:
            full = os.path.join(repo_root, rel)
            if os.path.exists(full):
                rc, _, _ = _git(repo_root, "ls-files", "--error-unmatch", rel)
                if rc != 0:
                    errors.append(f"  [SOFIMA-scripts] data loader file '{rel}' is untracked in git")

    if errors:
        msg = (
            "ERROR: Refusing to launch pipeline with dirty or untracked git state:\n"
            + "\n".join(errors)
            + "\nCommit or stash your changes first (or set ALLOW_DIRTY_GIT=1 for throwaway tests)."
        )
        raise RuntimeError(msg)


def collect_python_environment():
    pkgs = {}
    for label, dist_name in _PY_PACKAGES:
        try:
            pkgs[label] = importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            if label == "opencv":
                try:
                    import cv2  # type: ignore
                    pkgs[label] = getattr(cv2, "__version__", None)
                except Exception:
                    pass
    return {
        "runtime": "python",
        "python": platform.python_version(),
        "packages": pkgs,
    }


def _to_jsonable(val):
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, (list, tuple)):
        return [_to_jsonable(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _to_jsonable(v) for k, v in val.items()}
    if hasattr(val, "tolist"):
        return _to_jsonable(val.tolist())
    return str(val)


def extract_loader_metadata(data_module):
    meta = {}
    for attr in ("url", "n5path", "tile_space", "crop"):
        if hasattr(data_module, attr):
            meta[attr] = _to_jsonable(getattr(data_module, attr))
    return meta


def read_zattrs(zarr_path):
    zattrs_file = os.path.join(zarr_path, ".zattrs")
    if not os.path.isfile(zattrs_file):
        return {}
    with open(zattrs_file, "r", encoding="utf-8") as f:
        return json.load(f)


def write_zattrs_atomic(zarr_path, data):
    os.makedirs(zarr_path, exist_ok=True)
    zattrs_file = os.path.join(zarr_path, ".zattrs")
    fd, tmp_path = tempfile.mkstemp(prefix=".zattrs.", suffix=".tmp", dir=zarr_path)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
        os.replace(tmp_path, zattrs_file)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def record_zarr_provenance(
    zarr_path,
    stage,
    parameters,
    upstream_paths=(),
    command=None,
    extra_run_fields=None,
):
    zarr_path = os.path.abspath(zarr_path)
    attrs = read_zattrs(zarr_path)
    prov = attrs.get("provenance")
    if not isinstance(prov, dict):
        prov = {"schema_version": "1.0", "upstream": {}, "runs": []}
    prov.setdefault("schema_version", "1.0")
    upstream = prov.setdefault("upstream", {})
    runs = prov.setdefault("runs", [])

    for up in upstream_paths:
        if not up:
            continue
        up_abs = os.path.abspath(up)
        if not os.path.isdir(up_abs):
            continue
        up_attrs = read_zattrs(up_abs)
        up_prov = up_attrs.get("provenance")
        if isinstance(up_prov, dict):
            for k, v in up_prov.get("upstream", {}).items():
                upstream.setdefault(k, v)
            up_key = os.path.basename(os.path.normpath(up_abs))
            upstream[up_key] = {
                "path": up_abs,
                "runs": up_prov.get("runs", []),
            }

    run_entry = {
        "stage": stage,
        "timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": list(command) if command is not None else list(sys.argv),
        "parameters": _to_jsonable(parameters),
        "git": collect_git_info(),
        "environment": collect_python_environment(),
    }
    if extra_run_fields:
        for k, v in extra_run_fields.items():
            run_entry[k] = _to_jsonable(v)

    runs.append(run_entry)
    attrs["provenance"] = prov
    write_zattrs_atomic(zarr_path, attrs)
    return attrs


def _main():
    if len(sys.argv) >= 2 and sys.argv[1] == "check-clean":
        try:
            check_git_clean(loader_names=sys.argv[2:])
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            sys.exit(1)
        return
    print(f"Usage: {sys.argv[0]} check-clean [data_loader ...]", file=sys.stderr)
    sys.exit(2)


if __name__ == "__main__":
    _main()

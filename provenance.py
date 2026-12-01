#!/usr/bin/env python3
"""Git cleanliness checks and Zarr .zattrs provenance recording for SOFIMA pipelines."""

import datetime
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
SUBREPOS = (
    ("SOFIMA-scripts", REPO_ROOT),
    ("sofima", os.path.join(REPO_ROOT, "sofima")),
    ("connectomics", os.path.join(REPO_ROOT, "connectomics")),
)

_PY_PACKAGES = (
    ("jax", "jax"),
    ("jaxlib", "jaxlib"),
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("scikit-image", "scikit-image"),
    ("opencv", "opencv-python"),
    ("tensorstore", "tensorstore"),
    ("h5py", "h5py"),
)


def _git(repo_dir, *args):
    res = subprocess.run(
        ["git", "-C", repo_dir, *args],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.returncode, res.stdout.strip(), res.stderr.strip()


def collect_git_info(repo_root=REPO_ROOT):
    info = {}
    repos = (
        ("SOFIMA-scripts", repo_root),
        ("sofima", os.path.join(repo_root, "sofima")),
        ("connectomics", os.path.join(repo_root, "connectomics")),
    )
    for name, path in repos:
        if not os.path.isdir(path):
            continue
        rc, inside, _ = _git(path, "rev-parse", "--is-inside-work-tree")
        if rc != 0 or inside != "true":
            continue
        _, commit, _ = _git(path, "rev-parse", "HEAD")
        _, branch, _ = _git(path, "rev-parse", "--abbrev-ref", "HEAD")
        rc_rem, remote, _ = _git(path, "remote", "get-url", "origin")
        if rc_rem != 0:
            _, remotes_out, _ = _git(path, "remote")
            first_remote = remotes_out.splitlines()[0] if remotes_out else ""
            _, remote, _ = _git(path, "remote", "get-url", first_remote) if first_remote else (1, "", "")
        _, status, _ = _git(path, "status", "--porcelain", "--untracked-files=no")
        info[name] = {
            "remote": remote or None,
            "branch": branch or None,
            "commit": commit or None,
            "dirty": bool(status),
        }
    return info


def check_git_clean(loader_names=(), repo_root=REPO_ROOT):
    if os.environ.get("ALLOW_DIRTY_GIT") == "1":
        return
    errors = []
    repos = (
        ("SOFIMA-scripts", repo_root),
        ("sofima", os.path.join(repo_root, "sofima")),
        ("connectomics", os.path.join(repo_root, "connectomics")),
    )
    for name, path in repos:
        if not os.path.isdir(path):
            continue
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

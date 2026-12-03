#!/usr/bin/env zsh
set -euo pipefail

# launches dependent LSF cluster jobs for reference-anchored Step-2 mesh & invmap
# refinement across z = 1280..5597 (Section 4B of REPRODUCE-APHID-FINAL3.md):
#   1. N-planes-scan-impulses.py  (16-core CPU scan -> <basepath-s2>/scan_1280_6625.npz)
#   2. 24 parallel -q gpu_l4 slabs running N-planes-reanchor-mesh.py
#      - Slab 0 (5597 -> 5410) uses --seed-from-above (seeded from exact mesh[5598])
#      - Slabs 1..23 (5409 -> 1280) use 2-pass self-seeding from Section 4's mesh.*.zarr
#      - All 24 slabs pass --checkpoint-every 32 --scan-npz <basepath-s2>/scan_1280_6625.npz
#   3. Dependent 32-core N-planes-invmap.py across z = 1280..5597 (write_metadata=0)
#
# usage: ./N-planes-reanchor-mesh.sh <data-loader> <basepath-s2> <basepath-s1> <ref-s0-path> [patch-sizes] [strides] [scales] [k0] [k]
# e.g.   ./N-planes-reanchor-mesh.sh "data-aphid-N-planes" $OUT_ALIGN $OUT_STITCH $REF/multiscale.$PARAMS.zarr/s0

if (( $# < 4 )); then
    echo "usage: $0 <data-loader> <basepath-s2> <basepath-s1> <ref-s0-path> [patch-sizes] [strides] [scales] [k0] [k]" >&2
    exit 1
fi

data_loader=$1
basepath_s2=$2
basepath_s1=$3
ref_s0_path=$4
patch_size=${5:-256,128,64}
stride=${6:-64,32,16}
scales=${7:-1,2}
k0=${8:-0.01}
k=${9:-0.1}

params=patch${patch_size}.stride${stride}.scales${scales//,/}.k0${k0}.k${k}
project=${LSF_PROJECT:-cellmap}
logdir=${basepath_s2}/logs/methodC_slabs
scan_npz=${basepath_s2}/scan_1280_6625.npz

# Verify Section 4 outputs exist before submitting
for req in \
    "${basepath_s1}/stitched.s0.zarr/.zarray" \
    "${basepath_s2}/flow.${params}.zarr/.zarray" \
    "${basepath_s2}/mesh.${params}.zarr/.zarray" \
    "${basepath_s2}/invmap.${params}.zarr/.zarray" \
    "${ref_s0_path}/.zarray"; do
    if [[ ! -f "$req" ]]; then
        echo "ERROR: required Zarr metadata missing: $req (run Section 4 N-planes-align.sh first)" >&2
        exit 1
    fi
done

mkdir -p "$logdir"

extract_jobid() {
    if [[ "$1" =~ 'Job <([0-9]+)>' ]]; then
        echo "$match[1]"
    else
        echo "ERROR: could not parse LSF job ID from: $1" >&2
        exit 1
    fi
}

# 1. Impulse scan (z = 1280..6625) -> $basepath_s2/scan_1280_6625.npz
scan_wait=()
if [[ ! -f "$scan_npz" ]]; then
    scan_log=${logdir}/scan_1280_6625.log
    bsub_stdout=$(bsub -P"$project" -n 16 -W 60 -J "mC-scan-1280-6625" -oo "$scan_log" \
        conda run -n multi-sem --no-capture-output \
        python -u ./N-planes-scan-impulses.py \
            "$basepath_s2" "$basepath_s1" "$ref_s0_path" "$scan_npz" \
            --params "$params" --z-min 1280 --z-max 6625 --workers 16)
    scan_jobid=$(extract_jobid "$bsub_stdout")
    echo "Submitted impulse scan: Job <$scan_jobid> -> $scan_npz"
    scan_wait=(-w "done($scan_jobid)")
else
    echo "Reusing existing scan file: $scan_npz"
fi

# 2. 24 parallel GPU slabs covering z = 5597..1280 (disjoint per-plane Z chunks in mesh.*.zarr)
slabs=(
    "5597 5410"
    "5409 5220"
    "5219 5030"
    "5029 4840"
    "4839 4680"
    "4679 4490"
    "4489 4300"
    "4299 4110"
    "4109 3920"
    "3919 3730"
    "3729 3530"
    "3529 3330"
    "3329 3130"
    "3129 2930"
    "2929 2730"
    "2729 2530"
    "2529 2350"
    "2349 2175"
    "2174 2130"
    "2129 2085"
    "2084 1885"
    "1884 1685"
    "1684 1485"
    "1484 1280"
)

invmap_dependency=""
idx=0
for pair in "${slabs[@]}"; do
    zhi=${pair[(w)1]}
    zlo=${pair[(w)2]}
    jname=$(printf "mC-slab-%02d" $idx)
    logfile="${logdir}/${jname}_${zhi}_${zlo}.log"
    idx=$((idx + 1))

    if grep -lqs Successfully "$logfile" 2>/dev/null; then
        echo "Skipping already-completed slab $jname [$zhi -> $zlo]"
        continue
    fi

    extra_args=()
    if [[ "$zhi" == "5597" ]]; then
        extra_args=(--seed-from-above)
    fi

    bsub_stdout=$(bsub -P"$project" -n 4 -gpu "num=1" -q gpu_l4 -W 360 \
        -J "$jname" -oo "$logfile" "${scan_wait[@]}" \
        conda run -n multi-sem --no-capture-output \
        python -u ./N-planes-reanchor-mesh.py \
            "$data_loader" "$basepath_s2" "$basepath_s1" "$ref_s0_path" "$zhi" "$zlo" \
            --params "$params" --checkpoint-every 32 --scan-npz "$scan_npz" "${extra_args[@]}")
    jobid=$(extract_jobid "$bsub_stdout")
    invmap_dependency="${invmap_dependency}done($jobid)&&"
done

# 3. Dependent 32-core N-planes-invmap.py across z = 1280..5597 (~126 GB peak RSS)
invmap_log="${logdir}/invmap_1280_5597.log"
invmap_wait=()
if [[ -n "${invmap_dependency%&&}" ]]; then
    invmap_wait=(-w "${invmap_dependency%&&}")
fi
bsub_stdout=$(bsub -P"$project" -n 32 -W 180 -J "mC-invmap-low" \
    -oo "$invmap_log" "${invmap_wait[@]}" \
    conda run -n multi-sem --no-capture-output \
    python -u ./N-planes-invmap.py \
        "$data_loader" "$basepath_s2" 1280 5597 "$patch_size" "$stride" "$scales" "$k0" "$k" 32 0)
inv_jobid=$(extract_jobid "$bsub_stdout")
echo "Submitted dependent invmap job: Job <$inv_jobid> -> $invmap_log"

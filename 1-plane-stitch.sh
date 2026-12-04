#!/usr/bin/env zsh

# launches a cluster job to stitch tiles in a bunch of planes

# usage: ./1-plane-stitch.sh <scale> <patch_size> <stride> <k0> <k> <margins> <min_z> <max_z> <outpath> <chunk-size> [overlaps] [coarse-offsets]
# e.g. ./1-plane-stitch.sh 1 16 8 0.01 0.1 150,50,150,50 10770 10780 /nrs/cellmap/arthurb/aphid/stitch.patch16.stride8.scale1.k00.01.k0.1.crop0-0.margin100 1024

scale=$1
patch_size=$2
stride=$3
k0=$4
k=$5
margins=$6
MIN_Z=$7
MAX_Z=$8
outpath=$9
chunk_size=${10}
overlaps=${11:-100,200,400,800}
coarse_offsets=${12:-}

# not "|| exit 1": the site LSF profile aliases exit to "true;exit", which would make that exit unconditionally
if ! conda run -n multi-sem --no-capture-output python ./provenance.py check-clean "data-aphid-1-plane"; then
    exit 1
fi

bsub_flags=(-Pcellmap -n1 -gpu "num=1" -q gpu_l4 -W 1440)

mkdir -p "$outpath/logs"
if [[ -f "$outpath/stitched.s0.zarr/.zarray" ]]; then
    write_meta_expr="0"
else
    write_meta_expr="\$(( \$LSB_JOBINDEX == $MIN_Z ))"
fi

logfile=$outpath/logs/stitched.%I.s$scale.log
cmd="conda run -n multi-sem --no-capture-output \
     python -u ./1-plane-stitch.py \"data-aphid-1-plane\" \$LSB_JOBINDEX $scale $patch_size $stride $k0 $k $margins $outpath $write_meta_expr $chunk_size --overlaps $overlaps${coarse_offsets:+ --coarse-offsets '$coarse_offsets'} --z-range $MIN_Z,$MAX_Z --record-provenance \$(( \$LSB_JOBINDEX == $MIN_Z ))"
echo "$cmd" | bsub ${bsub_flags[@]} -J "1-plane-stitch[$MIN_Z-$MAX_Z]" -oo $logfile

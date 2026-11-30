#!/usr/bin/env zsh

# launches dependent cluster jobs for each step needed to align a stack of N planes

# usage: ./N-planes-align.sh <data-loader> <basepath> <min-z> <max-z> <patch-sizes> <strides> <scales> <k0> <k> <batch-size> <chunkxy-size> <chunkz-size> <num-slices-per-job>
# e.g. ./N-planes-align.sh "data-aphid-N-planes" /nrs/cellmap/arthurb/aphid/stitch.patch16.stride8.scale1.k00.01.k0.1.crop0-0.margin100 10770 10772 100,50 20,10 1,2 0.01 0.1 2048 1024 2 4

data_loader=$1
basepath=$2
minz=$3
maxz=$4
patch_size=$5
stride=$6
scales=$7
k0=$8
k=$9
batch_size=${10}
chunkxy=${11}
chunkz=${12}
nslices=${13}  # integer multiple of chunkz

if (( nslices % chunkz != 0 )) ; then
    echo nslices must be an integer multiple of chunkz
    exit
fi

jobid_regex='Job <\([0-9]*\)> '

# flow
mesh_dependency=
for z in $(seq $minz $nslices $maxz); do
    metadata=$((z==minz))
    maxz2=$(( z+nslices > maxz ? maxz : z+nslices ))

    params=minz${z}.maxz${maxz2}.patch${patch_size}.stride${stride}.scales${scales//,/}.k0${k0}.k${k}

    # n1 for 10 planes, n4 for 100 planes
    bsub_flags=(-Pcellmap -n4 -gpu "num=1" -q gpu_l4 -W 1440)
    logfile=$basepath/flow.${params}.log
    grep -lqs Successfully $logfile && continue
    bsub_stdout=`bsub ${bsub_flags[@]} -oo $logfile \
        conda run -n multi-sem --no-capture-output \
        python -u ./N-planes-flow.py $data_loader $basepath $z $maxz2 $patch_size $stride $scales $k0 $k $batch_size $metadata`
    jobid=`expr match "$bsub_stdout" "$jobid_regex"`
    mesh_dependency=${mesh_dependency}done\($jobid\)'&&'
done

params=minz${minz}.maxz${maxz}.patch${patch_size}.stride${stride}.scales${scales//,/}.k0${k0}.k${k}

midz=$(( (maxz - minz) / 2 + minz ))

# mesh, 1st half reverse order
invmap_dependency=
bsub_flags=(-Pcellmap -n1 -gpu "num=1" -q gpu_l4 -W 10080)
logfile=$basepath/mesh1.${params}.log
if ! grep -lqs Successfully $logfile ; then
    mesh_wait=()
    [[ -n "${mesh_dependency%&&}" ]] && mesh_wait=(-w "${mesh_dependency%&&}")
    bsub_stdout=`bsub ${bsub_flags[@]} -oo $logfile ${mesh_wait[@]} \
        conda run -n multi-sem --no-capture-output \
        python -u ./N-planes-mesh.py $data_loader $basepath $midz $minz $patch_size $stride $scales $k0 $k 1`
    jobid=`expr match "$bsub_stdout" "$jobid_regex"`
    invmap_dependency=${invmap_dependency}done\($jobid\)'&&'
fi

# mesh, 2nd half forward order
bsub_flags=(-Pcellmap -n1 -gpu "num=1" -q gpu_l4 -W 10080)
logfile=$basepath/mesh2.${params}.log
if ! grep -lqs Successfully $logfile ; then
    mesh_wait=()
    [[ -n "${mesh_dependency%&&}" ]] && mesh_wait=(-w "${mesh_dependency%&&}")
    bsub_stdout=`bsub ${bsub_flags[@]} -oo $logfile ${mesh_wait[@]} \
        conda run -n multi-sem --no-capture-output \
        python -u ./N-planes-mesh.py $data_loader $basepath $midz $maxz $patch_size $stride $scales $k0 $k 0`
    jobid=`expr match "$bsub_stdout" "$jobid_regex"`
    invmap_dependency=${invmap_dependency}done\($jobid\)'&&'
fi

# invmap
warp_dependency=
for z in $(seq $minz $nslices $maxz); do
    metadata=$((z==minz))
    maxz2=$(( z+nslices > maxz ? maxz : z+nslices ))

    params=minz${z}.maxz${maxz2}.patch${patch_size}.stride${stride}.scales${scales//,/}.k0${k0}.k${k}

    bsub_flags=(-Pcellmap -n$nslices -W 10080)
    logfile=$basepath/invmap.${params}.log
    grep -lqs Successfully $logfile && continue
    invmap_wait=()
    [[ -n "${invmap_dependency%&&}" ]] && invmap_wait=(-w "${invmap_dependency%&&}")
    bsub_stdout=`bsub ${bsub_flags[@]} -oo $logfile ${invmap_wait[@]} \
        conda run -n multi-sem --no-capture-output \
        python -u ./N-planes-invmap.py $data_loader $basepath $z $maxz2 $patch_size $stride $scales $k0 $k $nslices $metadata`
    jobid=`expr match "$bsub_stdout" "$jobid_regex"`
    warp_dependency=${warp_dependency}done\($jobid\)'&&'
done

# warp
params=minz${minz}.maxz${maxz}.patch${patch_size}.stride${stride}.scales${scales//,/}.k0${k0}.k${k}
bsub_flags=(-Pcellmap -W 10080)
logfile=$basepath/warp.${params}.log
warp2_dependency=
if ! grep -lqs Successfully $logfile ; then
    warp_wait=()
    [[ -n "${warp_dependency%&&}" ]] && warp_wait=(-w "${warp_dependency%&&}")
    bsub_stdout=`bsub ${bsub_flags[@]} -oo $logfile ${warp_wait[@]} \
        $HOME/.juliaup/bin/julia +1.12 --project=. -e "include(\"${data_loader}.jl\"); \
                  curr = load_data(\"$basepath\", 0); \
                  params = string(\"patch\", \"$patch_size\", \".stride\", \"$stride\", \".scales\", replace(\"$scales\", \",\"=>\"\"), \".k0\", \"$k0\", \".k\", \"$k\"); \
                  create_warp(size(curr), $chunkxy, $chunkz, \"$basepath\", params)"`
    jobid=`expr match "$bsub_stdout" "$jobid_regex"`
    warp2_dependency=done\($jobid\)
fi

multiscale_dependency=
minz0=$(( minz / chunkz * chunkz ))
for z in $(seq $minz0 $nslices $maxz); do
    minz2=$(( z < minz ? minz : z ))
    maxz2=$(( z+nslices-1 > maxz ? maxz : z+nslices-1 ))

    params=minz${minz2}.maxz${maxz2}.patch${patch_size}.stride${stride}.scales${scales//,/}.k0${k0}.k${k}

    bsub_flags=(-Pcellmap -n8 -W 1440)
    logfile=$basepath/warp.${params}.log
    grep -lqs Successfully $logfile && continue
    warp2_wait=()
    [[ -n "${warp2_dependency%&&}" ]] && warp2_wait=(-w "${warp2_dependency%&&}")
    bsub_stdout=`bsub ${bsub_flags[@]} -oo $logfile ${warp2_wait[@]} \
        $HOME/.juliaup/bin/julia +1.12 --project=. -t auto ./N-planes-warp.jl ${data_loader}.jl $basepath $minz2 $maxz2 $patch_size $stride $scales $k0 $k $chunkxy $chunkz`
    jobid=`expr match "$bsub_stdout" "$jobid_regex"`
    multiscale_dependency=${multiscale_dependency}done\($jobid\)'&&'
done

# multiscale
params=patch${patch_size}.stride${stride}.scales${scales//,/}.k0${k0}.k${k}
bsub_flags=(-Pcellmap -n16 -W 1440)
logfile=$basepath/multiscale.${params}.log
multi_wait=()
[[ -n "${multiscale_dependency%&&}" ]] && multi_wait=(-w "${multiscale_dependency%&&}")
bsub_stdout=`bsub ${bsub_flags[@]} -oo $logfile ${multi_wait[@]} \
    conda run -n multi-sem --no-capture-output \
    python -u ./multiscale.py $basepath warped.$params.zarr multiscale.$params.zarr 4 $chunkxy $chunkz`
jobid=`expr match "$bsub_stdout" "$jobid_regex"`
mv_dependency=done\($jobid\)
logfile=$basepath/cp.${params}.log
bsub_stdout=`bsub ${bsub_flags[@]} -oo $logfile -w $mv_dependency \
    mv $basepath/warped.$params.zarr $basepath/multiscale.$params.zarr/s0`

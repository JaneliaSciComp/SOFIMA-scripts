#!/usr/bin/env zsh

# launches dependent cluster jobs for each step needed to align a stack of N planes

# usage: ./N-planes-align.sh <data-loader> <basepath> <min-z> <max-z> <scale> <high_pass> <uniform> <threshold> <close> <patch-sizes> <strides> <scales> <k0> <k> <batch-size> <chunkxy-size> <chunkz-size> <num-slices-per-job>
# e.g. ./N-planes-align.sh "data-aphid-N-planes" /nrs/cellmap/arthurb/aphid/stitch.patch16.stride8.scale1.k00.01.k0.1.crop0-0.margin100 10770 10772 2 3 10 2 15 100,50 20,10 1,2 0.01 0.1 2048 1024 2 4

# in the alignment notebook,
#   flow[0] is from vol[1] onto vol[0]
#   mesh[0] is zeros, and mesh[1] is flow[0] == vol[1] -> vol[0]
#   invmap is same as mesh
#   block is same as mesh
# in this code though,
#   flow[1] is from vol[1] onto vol[0], otherwise mesh and invmap the same

data_loader=$1
basepath=$2
minz=$3
maxz=$4
scale=$5
high_pass=$6
uniform=$7
threshold=$8
close=$9
patch_size=${10}
stride=${11}
scales=${12}
k0=${13}
k=${14}
batch_size=${15}
chunkxy=${16}
chunkz=${17}
nslices=${18}  # integer multiple of chunkz

if (( nslices % chunkz != 0 )) ; then
    echo nslices must be an integer multiple of chunkz
    exit 1
fi

# not "|| exit 1": the site LSF profile aliases exit to "true;exit", which would make that exit unconditionally
if ! conda run -n multi-sem --no-capture-output python ./provenance.py check-clean "$data_loader"; then
    exit 1
fi

source ./${data_loader}.sh

jobid_regex='Job <\([0-9]*\)> '

# mask
mask_params=scale${scale}.high_pass${high_pass}.uniform${uniform}.threshold${threshold}.close${close}
params=minz${minz}.maxz${maxz}.${mask_params}
logfile=$basepath/mask.${params}.log
bsub_stdout=`bsub ${bsub_flags_create_mask[@]} -oo $logfile \
    julia +1.12 --project=. -e "include(\"${data_loader}.jl\"); include(\"provenance.jl\"); \
              curr = load_data(\"$basepath\", 0); \
              params = \"$mask_params\"; \
              create_mask(size(curr), $chunkxy, \"$basepath\", params); \
              record_zarr_provenance(joinpath(\"$basepath\", \"mask.\" * params * \".zarr\"), \"N-planes-mask\", \
                  Dict(\"data_loader\"=>\"$data_loader\", \"z_range\"=>[$minz, $maxz], \"scale\"=>$scale, \
                       \"high_pass\"=>$high_pass, \"uniform\"=>$uniform, \"threshold\"=>$threshold, \"close\"=>$close, \
                       \"chunkxy\"=>$chunkxy); \
                  upstream_paths=[joinpath(\"$basepath\", \"stitched.s0.zarr\")])"`
jobid=`expr match "$bsub_stdout" "$jobid_regex"`
mask_dependency=done\($jobid\)

flow_dependency=
for z in $(seq $minz $nslices $maxz); do
    metadata=$((z==minz))
    maxz2=$(( z+nslices-1 > maxz ? maxz : z+nslices-1 ))

    params=minz${z}.maxz${maxz2}.scale${scale}.high_pass${high_pass}.uniform${uniform}.threshold${threshold}.close${close}

    # n1 for 10 planes, n4 for 100 planes
    logfile=$basepath/mask.${params}.log
    grep -lqs Successfully $logfile && continue
    bsub_stdout=`bsub ${bsub_flags_mask[@]} -oo $logfile -w ${mask_dependency} \
        julia +1.12 --project=. ./N-planes-mask.jl ${data_loader}.jl $basepath $z $maxz2 $scale $high_pass $uniform $threshold $close`
    jobid=`expr match "$bsub_stdout" "$jobid_regex"`
    flow_dependency=${flow_dependency}done\($jobid\)'&&'
done

# flow
mesh_dependency=
minz0=$(( minz / nslices * nslices ))
for z in $(seq $minz0 $nslices $((maxz - 1))); do
    minz2=$(( z < minz ? minz : z ))
    maxz2=$(( z+nslices > maxz ? maxz : z+nslices ))
    metadata=$((minz2==minz))

    params=minz${minz2}.maxz${maxz2}.patch${patch_size}.stride${stride}.scales${scales//,/}.k0${k0}.k${k}

    # n1 for 10 planes, n4 for 100 planes
    logfile=$basepath/flow.${params}.log
    grep -lqs Successfully $logfile && continue
    bsub_stdout=`bsub ${bsub_flags_flow[@]} -oo $logfile -w ${flow_dependency%&&} \
        conda run -n multi-sem --no-capture-output \
        python -u ./N-planes-flow.py $data_loader $basepath $minz2 $maxz2 $scale $high_pass $uniform $threshold $close $patch_size $stride $scales $k0 $k $batch_size $metadata 0 --stack-z-range $minz,$maxz`
    jobid=`expr match "$bsub_stdout" "$jobid_regex"`
    mesh_dependency=${mesh_dependency}done\($jobid\)'&&'
done

# mesh
invmap_dependency=
minz0=$(( minz / nslices * nslices ))  # align slices
for z in $(seq $minz0 $nslices $((maxz - 1))); do
    minz2=$(( z < minz ? minz : z ))
    maxz2=$(( z+nslices > maxz ? maxz : z+nslices ))
    metadata=$((minz2==minz))

    params=minz${minz2}.maxz${maxz2}.patch${patch_size}.stride${stride}.scales${scales//,/}.k0${k0}.k${k}

    # n1 for 10 planes, n4 for 100 planes
    logfile=$basepath/mesh.${params}.log
    grep -lqs Successfully $logfile && continue
    bsub_stdout=`bsub ${bsub_flags_mesh[@]} -oo $logfile -w ${mesh_dependency%&&} \
        conda run -n multi-sem --no-capture-output \
        python -u ./N-planes-mesh.py $data_loader $basepath $minz2 $maxz2 $patch_size $stride $scales $k0 $k $metadata --stack-z-range $minz,$maxz`
    jobid=`expr match "$bsub_stdout" "$jobid_regex"`
    invmap_dependency=${invmap_dependency}done\($jobid\)'&&'
done

# invmap
meshXcoarse_dependency=
minz0=$(( minz / nslices * nslices ))
for z in $(seq $minz0 $nslices $((maxz - 1))); do
    minz2=$(( z < minz ? minz : z ))
    maxz2=$(( z+nslices > maxz ? maxz : z+nslices ))
    metadata=$((minz2==minz))

    params=minz${minz2}.maxz${maxz2}.patch${patch_size}.stride${stride}.scales${scales//,/}.k0${k0}.k${k}

    logfile=$basepath/invmap.${params}.log
    grep -lqs Successfully $logfile && continue
    bsub_stdout=`bsub ${bsub_flags_invmap[@]} -oo $logfile -w ${invmap_dependency%&&} \
        conda run -n multi-sem --no-capture-output \
        python -u ./N-planes-invmap.py $data_loader $basepath $minz2 $maxz2 $patch_size $stride $scales $k0 $k $nslices $metadata 0 --stack-z-range $minz,$maxz`
    jobid=`expr match "$bsub_stdout" "$jobid_regex"`
    meshXcoarse_dependency=${meshXcoarse_dependency}done\($jobid\)'&&'
done

params=minz${minz}.maxz${maxz}.patch${patch_size}.stride${stride}.scales${scales//,/}.k0${k0}.k${k}

# meshXcoarse
meshXfine_dependency=
logfile=$basepath/meshXcoarse.${params}.log
bsub_stdout=`bsub ${bsub_flags_meshXcoarse[@]} -oo $logfile -w ${meshXcoarse_dependency%&&} \
    conda run -n multi-sem --no-capture-output \
    python -u ./N-planes-meshXcoarse.py $data_loader $basepath $minz $maxz $patch_size $stride $scales $k0 $k $nslices`
jobid=`expr match "$bsub_stdout" "$jobid_regex"`
meshXfine_dependency=${meshXfine_dependency}done\($jobid\)'&&'

# meshXfine
invmapX_dependency=
logfile=$basepath/meshXfine.${params}.log
bsub_stdout=`bsub ${bsub_flags_meshXfine[@]} -oo $logfile -w ${meshXfine_dependency%&&} \
    conda run -n multi-sem --no-capture-output \
    python -u ./N-planes-meshXfine.py $data_loader $basepath $minz $maxz $patch_size $stride $scales $k0 $k $nslices`
jobid=`expr match "$bsub_stdout" "$jobid_regex"`
invmapX_dependency=${invmapX_dependency}done\($jobid\)'&&'

# invmapX
warp_dependency=
minz0=$(( minz / nslices * nslices ))
for z in $(seq $minz0 $nslices $maxz); do
    minz2=$(( z < minz ? minz : z ))
    maxz2=$(( z+nslices-1 > maxz ? maxz : z+nslices-1 ))
    metadata=$((minz2==minz))

    params=minz${minz2}.maxz${maxz2}.patch${patch_size}.stride${stride}.scales${scales//,/}.k0${k0}.k${k}

    logfile=$basepath/invmapX.${params}.log
    grep -lqs Successfully $logfile && continue
    bsub_stdout=`bsub ${bsub_flags_invmap[@]} -oo $logfile -w ${invmapX_dependency%&&} \
        conda run -n multi-sem --no-capture-output \
        python -u ./N-planes-invmap.py $data_loader $basepath $minz2 $maxz2 $patch_size $stride $scales $k0 $k $nslices $metadata 1 --stack-z-range $minz,$maxz`
    jobid=`expr match "$bsub_stdout" "$jobid_regex"`
    warp_dependency=${warp_dependency}done\($jobid\)'&&'
done

# warp
align_params=patch${patch_size}.stride${stride}.scales${scales//,/}.k0${k0}.k${k}
params=minz${minz}.maxz${maxz}.${align_params}
logfile=$basepath/warp.${params}.log
bsub_stdout=`bsub ${bsub_flags_create_warp[@]} -oo $logfile -w "${warp_dependency%&&}" \
    julia +1.12 --project=. -e "include(\"${data_loader}.jl\"); include(\"provenance.jl\"); \
              curr = load_data(\"$basepath\", 0); \
              params = \"$align_params\"; \
              create_warp(size(curr), $chunkxy, $chunkz, \"$basepath\", params); \
              record_zarr_provenance(joinpath(\"$basepath\", \"warped.\" * params * \".zarr\"), \"N-planes-warp\", \
                  Dict(\"data_loader\"=>\"$data_loader\", \"z_range\"=>[$minz, $maxz], \
                       \"patch_sizes\"=>[$patch_size], \"strides\"=>[$stride], \"scales\"=>[$scales], \
                       \"k0\"=>$k0, \"k\"=>$k, \"batch_size\"=>$batch_size, \
                       \"chunkxy\"=>$chunkxy, \"chunkz\"=>$chunkz, \"nslices\"=>$nslices); \
                  upstream_paths=[joinpath(\"$basepath\", \"stitched.s0.zarr\"), \
                                  joinpath(\"$basepath\", \"mask.$mask_params.zarr\"), \
                                  joinpath(\"$basepath\", \"invmapX.$align_params.zarr\")])"`
jobid=`expr match "$bsub_stdout" "$jobid_regex"`
warp2_dependency=done\($jobid\)

multiscale_dependency=
minz0=$(( minz / chunkz * chunkz ))
for z in $(seq $minz0 $nslices $maxz); do
    minz2=$(( z < minz ? minz : z ))
    maxz2=$(( z+nslices-1 > maxz ? maxz : z+nslices-1 ))

    params=minz${minz2}.maxz${maxz2}.patch${patch_size}.stride${stride}.scales${scales//,/}.k0${k0}.k${k}

    logfile=$basepath/warp.${params}.log
    grep -lqs Successfully $logfile && continue
    bsub_stdout=`bsub ${bsub_flags_warp[@]} -oo $logfile -w "${warp2_dependency%&&}" \
        julia +1.12 --project=. -t auto ./N-planes-warp.jl ${data_loader}.jl $basepath $minz2 $maxz2 $patch_size $stride $scales $k0 $k $chunkxy $chunkz`
    jobid=`expr match "$bsub_stdout" "$jobid_regex"`
    multiscale_dependency=${multiscale_dependency}done\($jobid\)'&&'
done

# multiscale
params=patch${patch_size}.stride${stride}.scales${scales//,/}.k0${k0}.k${k}
logfile=$basepath/multiscale.${params}.log
bsub_stdout=`bsub ${bsub_flags_multiscale[@]} -oo $logfile -w ${multiscale_dependency%&&} \
    conda run -n multi-sem --no-capture-output \
    python -u ./multiscale.py $basepath warped.$params.zarr multiscale.$params.zarr 4 $chunkxy $chunkz`
jobid=`expr match "$bsub_stdout" "$jobid_regex"`
mv_dependency=done\($jobid\)
logfile=$basepath/cp.${params}.log
bsub_stdout=`bsub ${bsub_flags_mv[@]} -oo $logfile -w $mv_dependency \
    mv $basepath/warped.$params.zarr $basepath/multiscale.$params.zarr/s0`

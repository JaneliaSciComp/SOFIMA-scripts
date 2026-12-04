# ./2-planes-align.sh <data-loader> <basepath> <top> <bot> <patch-sizes> <strides> <scales> <k0> <k> <batch-size> <chunk>

# ./2-planes-align.sh data-hess-2-planes /nrs/hess/data/hess_wafers_60_61/export/zarr_datasets/surface-align/run_20251219_110000/pass03-scale2 flat-w61_serial_080_to_089-w61_s080_r00-top-face.zarr flat-w61_serial_070_to_079-w61_s079_r00-bot-face.zarr 256,128,64 64,32,16 0,1,2 0.01 0.1 1024 1024

# ./2-planes-align.sh data-velella-2-planes /nrs/cellmap/arthurb/velella/alpha5 7995 7996 256,128,64 64,32,16 0,1,2 0.01 0.1 1024 1024

data_loader=$1
basepath=$2
top=$3
bot=$4
patch_size=$5
stride=$6
scales=$7
k0=$8
k=$9
batch_size=${10}
chunk=${11}

# not "|| exit 1": the site LSF profile aliases exit to "true;exit", which would make that exit unconditionally
if ! conda run -n multi-sem --no-capture-output python ./provenance.py check-clean "$data_loader"; then
    exit 1
fi

source ./${data_loader}.sh

params=patch${patch_size}.stride${stride}.top${top%.*}.scales${scales//,/}.k0${k0}.k${k}

jobid_regex='Job <\([0-9]*\)> '

# flow-mesh
logfile=$basepath/flow-mesh.$params.log
bsub_stdout=`bsub ${bsub_flags_flow_mesh[@]} -oo $logfile \
    conda run -n multi-sem --no-capture-output \
    python -u ./2-planes-flow-mesh.py $data_loader $basepath $top $bot $patch_size $stride $scales $k0 $k $batch_size 0`
jobid=`expr match "$bsub_stdout" "$jobid_regex"`
dependency=done\($jobid\)

# invmap
logfile=$basepath/invmap.$params.log
bsub_stdout=`bsub ${bsub_flags_invmap[@]} -w "$dependency" -oo $logfile \
    conda run -n multi-sem --no-capture-output \
    python -u ./2-planes-invmap.py $data_loader $basepath $top $patch_size $stride $scales $k0 $k $chunk $nprocs --bot "$bot" --batch-size "$batch_size"`
jobid=`expr match "$bsub_stdout" "$jobid_regex"`
dependency=done\($jobid\)

# warp
logfile=$basepath/warp.$params.log
bsub_stdout=`bsub ${bsub_flags_warp[@]} -w "$dependency" -oo $logfile \
    julia +1.12 --project=. -t auto ./2-planes-warp.jl ${data_loader}.jl $basepath $top $bot $patch_size $stride $scales $k0 $k $chunk`
jobid=`expr match "$bsub_stdout" "$jobid_regex"`
dependency=done\($jobid\)

# multiscale
logfile=$basepath/multiscale.${params}.log
bsub_stdout=`bsub ${bsub_flags_multiscale[@]} -oo $logfile -w ${dependency} \
    conda run -n multi-sem --no-capture-output \
    python -u ./multiscale.py $basepath warped.$params.zarr multiscale.$params.zarr 4 $chunk 1`
jobid=`expr match "$bsub_stdout" "$jobid_regex"`
mv_dependency=done\($jobid\)
logfile=$basepath/cp.${params}.log
bsub_stdout=`bsub ${bsub_flags_mv[@]} -oo $logfile -w $mv_dependency \
    mv $basepath/warped.$params.zarr $basepath/multiscale.$params.zarr/s0`

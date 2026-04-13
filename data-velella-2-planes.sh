bsub_flags_flow_mesh=(-Pcellmap -n1 -gpu "num=1" -q gpu_l4 -W 1440)
nprocs=2
bsub_flags_invmap=(-Pcellmap -n$nprocs -W 1440)
bsub_flags_warp=(-Pcellmap -n8 -W 1440)   # only needs -n1 for RAM but will use more CPU if given
bsub_flags_multiscale=(-Pcellmap -n16 -W 1440)
bsub_flags_mv=(-Pcellmap -n1 -W 1440)

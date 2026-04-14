set -x

target_dir=our_models/GRASP-base-4B

local_dir=models/GRASP-base-4B/global_step_1000/actor

python3 legacy_model_merger.py merge \
    --backend fsdp \
    --local_dir  $local_dir \
    --target_dir $target_dir
    


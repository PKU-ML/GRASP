#!/bin/bash
set -x

which python
which pip
echo "Using Python: $PYTHON"
$PYTHON --version

ulimit -n 65535
ulimit -s 8192
export RAY_DISABLE_FAULTHANDLER=1

node_rank=$($PYTHON -c "import os, json; print(json.loads(os.environ['AFO_ENV_CLUSTER_SPEC'])['index'])")
echo "Node rank is ${node_rank}"

tensorboard_dir="tensorboard_result/GRASP_sft_4B"
export TENSORBOARD_DIR="$tensorboard_dir"

train_path="our_datasets/GRASP_SFT/train.parquet"
test_path="our_datasets/GRASP_SFT/test.parquet"

train_files="['$train_path']"
test_files="['$test_path']"

torchrun --nnodes=1 --nproc_per_node=8 \
    -m verl.trainer.fsdp_sft_trainer \
    data.train_files="$train_files" \
    data.val_files="$test_files" \
    data.multiturn.enable=true \
    data.multiturn.messages_key=messages \
    data.micro_batch_size=8 \
    data.max_length=8192 \
    data.truncation=right \
    +data.ignore_input_ids_mismatch=true \
    +ray_kwargs.ray_init.runtime_env.env_vars.TENSORBOARD_DIR="$tensorboard_dir" \
    model.partial_pretrain=models/Qwen3-4B-Thinking-2507 \
    trainer.default_local_dir=models/GRASP_sft_4B \
    trainer.default_hdfs_dir=null \
    trainer.project_name=multiturn-sft \
    trainer.experiment_name=GRASP_sft_4B \
    trainer.logger='["console","tensorboard"]' \
    trainer.save_freq=50 \
    trainer.test_freq=50 \
    trainer.max_ckpt_to_keep=5 \
    trainer.total_epochs=200 \
    trainer.total_training_steps=500 \
    use_remove_padding=true $@
# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
将 parquet 格式的数据集转换为训练所需的格式
原数据集包含字段: "prompt", "answer", "task", "data_source", "node_index"
输入文件夹包含: cora_train.parquet 和 cora_test.parquet
"""

import argparse
import os

import datasets
import pandas as pd
import yaml

from verl.utils.hdfs_io import copy, makedirs


instruction = """Think carefully and break down the problem step by step. Present the final answer in <answer>ANSWER</answer> format, where ANSWER is the final result or expression.""".strip()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_dir",
        default="datasets/GRASP",
        help="输入文件夹路径",
    )
    parser.add_argument(
        "--local_save_dir",
        default="our_datasets/GRASP_no_tool",
        help="预处理后数据集的保存目录",
    )
    parser.add_argument("--hdfs_dir", default=None, help="HDFS 目录（可选）")

    args = parser.parse_args()


    input_dir = args.input_dir
    local_save_dir = os.path.expanduser(args.local_save_dir)
    os.makedirs(local_save_dir, exist_ok=True)

    datasets_dict = {}
    for split in ["train", "test"]:
        parquet_file = os.path.join(input_dir, f"{split}.parquet")
        df = pd.read_parquet(parquet_file)
        datasets_dict[split] = datasets.Dataset.from_pandas(df)
    
    # 处理函数
    def make_map_fn(split):
        def process_fn(example, idx):
            prompt_raw = example.get("prompt", "")
            answer_raw = example.get("answer", "")
            task = example.get("task", "")
            dataset_name = example.get("dataset_name", "")
            node_index = example.get("node_index", idx)
            direction = example.get("direction") or ""
            nodes = example.get("nodes") or ""
            edges = example.get("edges") or ""
            samples = example.get("samples") or ""
            name_to_id_mapping = example.get("name_to_id_mapping") or ""
            if dataset_name == "real_erdos":
                assert name_to_id_mapping

            data = {
                "data_source": "GRASP" if dataset_name.lower() not in ["erdos", "real_erdos"] else dataset_name.lower(),
                "prompt": [
                    {
                        "role": "user",
                        "content": prompt_raw + "\n" + instruction + "\n"
                    }
                ],
                "ability": task,
                "reward_model": {"style": "rule", "ground_truth": answer_raw},
                "extra_info": {
                    "split": split,
                    "index": idx,
                    "answer": answer_raw,
                    "question": prompt_raw,
                    "task": task,
                    "node_index": node_index,
                    "direction": direction,
                    "nodes": nodes,
                    "edges": edges,
                    "samples": samples,
                    "name_to_id_mapping": name_to_id_mapping,
                },
            }
            return data

        return process_fn

    # 处理每个数据集
    for split_name, dataset in datasets_dict.items():
        print(f"处理 {split_name} 数据集，共 {len(dataset)} 条数据...")
        processed_dataset = dataset.map(function=make_map_fn(split_name), with_indices=True)
        
        # 保存为 parquet
        output_file = os.path.join(local_save_dir, f"{split_name}.parquet")
        processed_dataset.to_parquet(output_file)
        print(f"已保存到: {output_file}")

    # 如果指定了 HDFS 目录，则复制文件
    if args.hdfs_dir is not None:
        makedirs(args.hdfs_dir)
        copy(src=local_save_dir, dst=args.hdfs_dir)
        print(f"已复制到 HDFS: {args.hdfs_dir}")
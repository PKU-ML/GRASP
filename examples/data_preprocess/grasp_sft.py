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
将 parquet 格式的数据集转换为 SFT 训练所需的格式

支持两种格式：
1. 多轮对话格式 (MultiTurnSFTDataset): 使用 messages 字段
2. 单轮对话格式 (SFTDataset): 使用 prompt 和 response 字段
"""

import argparse
import os

import datasets
import pandas as pd
import yaml

from verl.utils.hdfs_io import copy, makedirs


system_instruction = """You are a helpful AI assistant capable of using various tools.

    Core Principles:
    1. Never generate false or fabricated information.
    2. Use tools when external information is required.
    3. Provide direct answers when no tool is needed.

    Response Format Rules:

    【Situation 1: Need to think/reason before answering】
    <think>Your reasoning process here...</think>
    <answer>Final answer based on your reasoning...</answer>

    【Situation 2: Have enough information to answer directly】
    <answer>Direct answer here...</answer>

    【Situation 3: Need to use a tool】
    <think>Explain why you need to use a tool</think>
    <tool_call>{"name": "tool_name", "arguments": {"arg_name": "value"}}</tool_call>

    Tool calls MUST use this exact JSON format:
    {
        "name": "tool_name",
        "arguments": {
            "arg1": "value1",
            "arg2": "value2"
        }
    }

    Examples:
    {"name": "query_neighbor_information", "arguments": {"node_index": 1, "dataset_name": "cora", "k": 1}}
    {"name": "execute_code", "arguments": {"code_string": "x=3\ny=12\nresult=x+y\n"}}

    【Situation 4: After receiving tool response】
    <tool_response>The tool's response will appear here</tool_response>
    You now have two options:

        Option A: If you need more information from another tool
        <think>Explain why you need to use another tool</think>
        <tool_call>{"name": "next_tool_name", "arguments": {...}}</tool_call>

        Option B: If you have sufficient information
        <think>Analyze all gathered information</think>
        <answer>Final comprehensive answer</answer>

    Important Notes:
    - After a tool call, the system will return results within <tool_response> tags
    - You can think and make additional tool calls after receiving tool responses
    - Continue until you have sufficient information to provide a final answer
    - Always use the specified tag format
    - Keep responses clear and concise
    
    --- TOOL CONFIGURATION ---"""


def get_instructions(dataset_name: str):
    if dataset_name in ["cora", "arxiv", "pubmed"]:
        return (
            "You can view the paper as a node in a co-citation graph, where the connected nodes have citation relationships.\n"
            "If you are not sure about the category of the paper, you can query the information of its k-hop connected papers, which may help you to make a better decision.\n"
        )
    elif dataset_name == "wikics":
        return (
            "You can view the entry as a node in a Wikipedia graph, where the edges represent two terms that have hyperlinks.\n"
            "If you are not sure about the category of the entry, you can query the information of its k-hop connected entries, which may help you to make a better decision.\n"
        )
    elif dataset_name == "products":
        return (
            "You can view the product as a node in a co-purchase network from the Amazon platform, where edges represent two products that are co-purchased together.\n"
            "If you are not sure about the category of the product, you can query the information of its k-hop connected products, which may help you to make a better decision.\n"
        )
    elif dataset_name == "fb15k237":
        return (
            "You can view the entity as a node in a Freebase graph, where the edges represent two entities that have a relationship.\n"
            "If you are not sure about the category of the relationship, you can query the information of a node's k-hop connected entities, which may help you to make a better decision.\n"
        )
    elif dataset_name == "wn18rr":
        return (
            "You can view the word as a node in a WordNet graph, where the edges represent two entities that have a relationship.\n"
            "If you are not sure about the category of the relationship, you can query the information of a node's k-hop connected words, which may help you to make a better decision.\n"
        )
    elif dataset_name == "ml1m":
        return (
            "You can view the user or movie as a node in a recommendation graph from a movie rating platform., where the edges represent the rating a user gives to a movie.\n"
            "If you are not sure about the rating, you can query the information of the node's k-hop connected nodes, which may help you to make a better decision.\n"
        )
    elif dataset_name in ["explain_graphs", "scene_graphs"]:
        return ""
    elif dataset_name in ["erdos", "real_erdos"]:
        return "If necessary, you can provide Python code as a string argument to the code execution tool.\n"
    else:
        raise ValueError(f"Unsupported dataset name: {dataset_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_dir",
        default="datasets/GRASP_SFT",
        help="输入文件夹路径，包含 train.parquet 和 test.parquet",
    )
    parser.add_argument(
        "--local_save_dir",
        default="our_datasets/GRASP_SFT",
        help="预处理后数据集的保存目录",
    )
    parser.add_argument("--hdfs_dir", default=None, help="HDFS 目录（可选）")
    parser.add_argument(
        "--format",
        choices=["multiturn", "singleturn"],
        default="multiturn",
        help="数据格式：multiturn (使用 messages 字段) 或 singleturn (使用 prompt 和 response 字段)",
    )
    parser.add_argument(
        "--tool_config_path",
        default="configs/grasp_tool_config.yaml",
        help="工具配置文件路径",
    )

    args = parser.parse_args()

    # 读取 graph_query_tool 的 tool_schema，并拼接到 system_instruction 后面
    if os.path.exists(args.tool_config_path):
        with open(args.tool_config_path, "r", encoding="utf-8") as f:
            tool_config = yaml.safe_load(f)
        tool_number = len(tool_config["tools"])
        for i in range(tool_number):
            tool_schema = tool_config["tools"][i]["tool_schema"]
            tool_schema_str = yaml.safe_dump(tool_schema, sort_keys=False, allow_unicode=True)
            system_instruction = system_instruction + "\n\n" + tool_schema_str
    else:
        print(f"警告: 工具配置文件不存在: {args.tool_config_path}，将使用默认 system_instruction")

    input_dir = args.input_dir
    local_save_dir = os.path.expanduser(args.local_save_dir)
    os.makedirs(local_save_dir, exist_ok=True)

    # 读取 train.parquet 和 test.parquet
    datasets_dict = {}
    for split in ["train", "test"]:
        parquet_file = os.path.join(input_dir, f"{split}.parquet")
        if os.path.exists(parquet_file):
            df = pd.read_parquet(parquet_file)
            datasets_dict[split] = datasets.Dataset.from_pandas(df)
        else:
            print(f"警告: 文件不存在: {parquet_file}")

    # 处理函数
    def make_map_fn(split, format_type):
        def process_fn(example, idx):
            prompt_raw = example.get("prompt", "")
            answer_raw = example.get("answer", "")
            task = example.get("task", "")
            dataset_name = example.get("dataset_name", "")
            node_index = example.get("node_index", idx)
            # 统一处理可能为 None 的字段，确保类型一致
            direction = example.get("direction") or ""
            nodes = example.get("nodes") or ""
            edges = example.get("edges") or ""
            samples = example.get("samples") or ""

            instructions = get_instructions(dataset_name)

            if format_type == "multiturn":
                # 多轮对话格式：使用 messages 字段
                # 适合 MultiTurnSFTDataset
                messages = [
                    {
                        "role": "system",
                        "content": system_instruction,
                    },
                    {
                        "role": "user",
                        "content": prompt_raw + "\n" + instructions + "\n" if instructions else prompt_raw,
                    },
                    {
                        "role": "assistant",
                        "content": answer_raw,
                    },
                ]

                data = {
                    "messages": messages,
                    # 可选：保留元数据
                    "data_source": "GRASP" if dataset_name.lower() not in ["erdos", "real_erdos"] else dataset_name.lower(),
                    "task": task,
                    "dataset_name": dataset_name,
                    "split": split,
                    "index": idx,
                }
            else:
                # 单轮对话格式：使用 prompt 和 response 字段
                # 适合 SFTDataset
                # 将 system 和 user 消息合并为 prompt 字符串
                user_content = prompt_raw + "\n" + instructions + "\n" if instructions else prompt_raw
                # 可以选择只使用 user content，或者包含 system instruction
                # 这里我们使用完整的 prompt（包含 system instruction）
                prompt_text = f"{system_instruction}\n\n{user_content}"

                data = {
                    "prompt": prompt_text,
                    "response": answer_raw,
                    # 可选：保留元数据
                    "data_source": "GRASP" if dataset_name.lower() not in ["erdos", "real_erdos"] else dataset_name.lower(),
                    "task": task,
                    "dataset_name": dataset_name,
                    "split": split,
                    "index": idx,
                }

            return data

        return process_fn

    # 处理每个数据集
    for split_name, dataset in datasets_dict.items():
        print(f"处理 {split_name} 数据集，共 {len(dataset)} 条数据...")
        processed_dataset = dataset.map(
            function=make_map_fn(split_name, args.format), with_indices=True
        )

        # 保存为 parquet
        output_file = os.path.join(local_save_dir, f"{split_name}.parquet")
        processed_dataset.to_parquet(output_file)
        print(f"已保存到: {output_file}")
        print(f"数据格式: {args.format}")
        if args.format == "multiturn":
            print("  使用字段: messages (包含 system, user, assistant 消息)")
        else:
            print("  使用字段: prompt (字符串), response (字符串)")

    # 如果指定了 HDFS 目录，则复制文件
    if args.hdfs_dir is not None:
        makedirs(args.hdfs_dir)
        copy(src=local_save_dir, dst=args.hdfs_dir)
        print(f"已复制到 HDFS: {args.hdfs_dir}")
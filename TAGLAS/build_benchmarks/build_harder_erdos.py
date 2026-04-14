import datasets
import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Set
import ast
import networkx as nx
import re
import json


def construct_graph(nodes, edges, direction):
    assert direction in ['directed', 'undirected']
    nodes = ast.literal_eval(nodes)
    nodes = list(range(nodes[0], nodes[1] + 1))
    edges = ast.literal_eval(edges)
    
    G = nx.Graph() if direction == 'undirected' else nx.DiGraph()
    G.add_nodes_from(nodes)

    if len(edges[0]) == 2:
        G.add_edges_from(edges)
    else:
        G.add_weighted_edges_from(edges)

    return G
    


def sample_subset(dataset_path, train_samples = 20, test_samples = 10, seed = 2026):
    special_tasks = ["node_number", "edge_number", "isomophic_mapping"]
    dataset_path = Path(dataset_path)
    rng = np.random.default_rng(seed)
    
    print(f"正在读取数据集...")
    train_df = pd.read_parquet(dataset_path / "train.parquet")
    test_df = pd.read_parquet(dataset_path / "test.parquet")
    print(f"训练集大小: {len(train_df)}")
    print(f"测试集大小: {len(test_df)}")
    
    all_tasks = sorted(set(train_df["task"].unique()) | set(test_df["task"].unique()))

    train_df["_unique_id"] = train_df.index
    test_df["_unique_id"] = test_df.index + len(train_df)  # 确保不重叠
    
    sampled_train = []
    sampled_test = []
    used_ids: Set = set()
    
    print(f"\n开始采样...")
    for task in all_tasks:
        if task in special_tasks:
            continue

        print(f"\n处理任务: {task}")
        task_train = train_df[train_df["task"] == task].copy()
        task_test = test_df[test_df["task"] == task].copy()
        
        available_train = task_train[~task_train["_unique_id"].isin(used_ids)]
        if len(available_train) < train_samples:
            print(f"  警告: 任务 {task} 的训练数据不足，只有 {len(available_train)} 条可用")
        
        train_indices = rng.choice(
            len(available_train), 
            size=min(train_samples, len(available_train)), 
            replace=False
        )
        sampled_train_task = available_train.iloc[train_indices]
        sampled_train.append(sampled_train_task)
        used_ids.update(sampled_train_task["_unique_id"].tolist())
        print(f"  采样训练数据: {len(sampled_train_task)} 条")
        

        available_test = task_test[~task_test["_unique_id"].isin(used_ids)]
        if len(available_test) < test_samples:
            print(f"  警告: 任务 {task} 的测试数据不足，只有 {len(available_test)} 条可用")
        
        test_indices = rng.choice(
            len(available_test),
            size=min(test_samples, len(available_test)),
            replace=False
        )
        sampled_test_task = available_test.iloc[test_indices]
        sampled_test.append(sampled_test_task)
        used_ids.update(sampled_test_task["_unique_id"].tolist())
        print(f"  采样测试数据: {len(sampled_test_task)} 条")
    
    final_train_df = pd.concat(sampled_train, ignore_index=True)
    final_test_df = pd.concat(sampled_test, ignore_index=True)
    
    if "_unique_id" in final_train_df.columns:
        final_train_df = final_train_df.drop(columns=["_unique_id"])
    if "_unique_id" in final_test_df.columns:
        final_test_df = final_test_df.drop(columns=["_unique_id"])
    
    final_train_df["dataset_name"] = "hard_erdos"
    final_test_df["dataset_name"] = "hard_erdos"
    
    print(f"\n采样完成!")
    print(f"最终训练集大小: {len(final_train_df)}")
    print(f"最终测试集大小: {len(final_test_df)}")
    return final_train_df, final_test_df


def extract_graph_description_simple(text):
    pattern = r'^(Here is (?:an?)\s+(?:undirected|directed)\s+graph.*?)(?=\n\n|$|\nQuestion:)'
    match = re.search(pattern, text, re.DOTALL | re.MULTILINE)
    return match.group(1) if match else None


def transform_single_row(row):
    index = row.name + offset + 1
    extracted = extract_graph_description_simple(row["prompt"])
    graph = construct_graph(row["nodes"], row["edges"], row["direction"])
    graph_dict = nx.node_link_data(graph, edges="edges")
    with open(f"{graph_path}/erdos_graph_{index}.json", "w") as f:
        json.dump(graph_dict, f, indent=2)
    new_prompt = f"The input graph is {row['direction']}. It has {graph.number_of_nodes()} nodes (NOTE: the node index starts from 1) and {graph.number_of_edges()} edges.\nThe graph is from erdos_graph_{index}."
    return row["prompt"].replace(extracted, new_prompt)


def transform_datasets(df: pd.DataFrame) -> pd.DataFrame:
    df_transformed = df.copy()
    df_transformed["prompt"] = df_transformed.apply(transform_single_row, axis=1)
    return df_transformed


erdos_path = "datasets/Erdos/data"
graph_path = "datasets/ErdosGraph"
save_path = "datasets/HardErdos"
os.makedirs(graph_path, exist_ok=True)
os.makedirs(save_path, exist_ok=True)

dataset = datasets.load_dataset(erdos_path)
train_df, test_df = sample_subset(erdos_path)
print(train_df.iloc[0]["prompt"])

offset = 0
transformed_train_df = transform_datasets(train_df)
print(transformed_train_df.iloc[0]["prompt"])
transformed_train_df.to_parquet(f"{save_path}/train.parquet")

offset = len(transformed_train_df)
transformed_test_df = transform_datasets(test_df)
transformed_test_df.to_parquet(f"{save_path}/test.parquet")


if __name__ == "__main__":
    with open(f"{graph_path}/erdos_graph_1.json", "r") as f:
        loaded_dict = json.load(f)

    # 重新创建图
    G_loaded = nx.node_link_graph(loaded_dict, edges="edges")
    print(G_loaded.nodes())
    print(G_loaded.edges())
    

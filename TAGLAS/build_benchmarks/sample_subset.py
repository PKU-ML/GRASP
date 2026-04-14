#!/usr/bin/env python3
"""
从Erdos数据集中采样子集：
- node_number, edge_number, degree 三个任务：每个采样10条训练数据
- 其他任务：每个采样20条训练数据
- 所有任务：每个采样10条测试数据
- 确保训练集和测试集不重叠
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Set


def sample_subset(
    dataset_path: str,
    output_path: str = None,
    special_tasks: List[str] = None,
    train_samples_special: int = 10,
    train_samples_other: int = 20,
    test_samples: int = 10,
    seed: int = 42,
):
    """
    从数据集中采样子集
    
    Args:
        dataset_path: 数据集目录路径
        output_path: 输出目录路径，如果为None则使用dataset_path
        special_tasks: 特殊任务列表（采样数量较少）
        train_samples_special: 特殊任务的训练样本数
        train_samples_other: 其他任务的训练样本数
        test_samples: 所有任务的测试样本数
        seed: 随机种子
    """
    if special_tasks is None:
        special_tasks = ["node_number", "edge_number", "degree"]
    
    dataset_path = Path(dataset_path)
    train_file = dataset_path / "train.parquet"
    test_file = dataset_path / "test.parquet"
    
    if not train_file.exists():
        raise FileNotFoundError(f"训练文件不存在: {train_file}")
    if not test_file.exists():
        raise FileNotFoundError(f"测试文件不存在: {test_file}")
    
    # 设置随机种子
    rng = np.random.default_rng(seed)
    
    print(f"正在读取数据集...")
    train_df = pd.read_parquet(train_file)
    test_df = pd.read_parquet(test_file)
    
    print(f"训练集大小: {len(train_df)}")
    print(f"测试集大小: {len(test_df)}")
    
    # 检查是否有task字段
    if "task" not in train_df.columns:
        raise ValueError("训练集中没有找到'task'字段")
    if "task" not in test_df.columns:
        raise ValueError("测试集中没有找到'task'字段")
    
    # 获取所有任务
    all_tasks = sorted(set(train_df["task"].unique()) | set(test_df["task"].unique()))
    print(f"发现的任务: {all_tasks}")
    
    # 创建唯一标识符用于去重（如果数据有唯一ID则使用，否则使用索引）
    # 假设可能有id字段，如果没有则创建基于内容的hash
    if "id" in train_df.columns and "id" in test_df.columns:
        train_df["_unique_id"] = train_df["id"]
        test_df["_unique_id"] = test_df["id"]
        use_id = True
    else:
        # 使用索引作为唯一标识符（假设训练集和测试集本身不重叠）
        train_df["_unique_id"] = train_df.index
        test_df["_unique_id"] = test_df.index + len(train_df)  # 确保不重叠
        use_id = False
    
    sampled_train = []
    sampled_test = []
    used_ids: Set = set()
    
    print(f"\n开始采样...")
    for task in all_tasks:
        print(f"\n处理任务: {task}")
        
        # 获取该任务的训练和测试数据
        task_train = train_df[train_df["task"] == task].copy()
        task_test = test_df[test_df["task"] == task].copy()
        
        print(f"  训练数据: {len(task_train)} 条")
        print(f"  测试数据: {len(task_test)} 条")
        
        # 确定训练采样数量
        if task in special_tasks:
            train_sample_size = train_samples_special
        else:
            train_sample_size = train_samples_other
        
        # 采样训练数据
        if len(task_train) > 0:
            available_train = task_train[~task_train["_unique_id"].isin(used_ids)]
            if len(available_train) < train_sample_size:
                print(f"  警告: 任务 {task} 的训练数据不足，只有 {len(available_train)} 条可用")
                train_sample_size = len(available_train)
            
            if train_sample_size > 0:
                train_indices = rng.choice(
                    len(available_train), 
                    size=min(train_sample_size, len(available_train)), 
                    replace=False
                )
                sampled_train_task = available_train.iloc[train_indices]
                sampled_train.append(sampled_train_task)
                used_ids.update(sampled_train_task["_unique_id"].tolist())
                print(f"  采样训练数据: {len(sampled_train_task)} 条")
        
        # 采样测试数据（排除已使用的ID）
        if len(task_test) > 0:
            available_test = task_test[~task_test["_unique_id"].isin(used_ids)]
            if len(available_test) < test_samples:
                print(f"  警告: 任务 {task} 的测试数据不足，只有 {len(available_test)} 条可用")
                test_sample_size = len(available_test)
            else:
                test_sample_size = test_samples
            
            if test_sample_size > 0:
                test_indices = rng.choice(
                    len(available_test),
                    size=min(test_sample_size, len(available_test)),
                    replace=False
                )
                sampled_test_task = available_test.iloc[test_indices]
                sampled_test.append(sampled_test_task)
                used_ids.update(sampled_test_task["_unique_id"].tolist())
                print(f"  采样测试数据: {len(sampled_test_task)} 条")
    
    # 合并所有采样的数据
    if sampled_train:
        final_train_df = pd.concat(sampled_train, ignore_index=True)
    else:
        final_train_df = pd.DataFrame()
    
    if sampled_test:
        final_test_df = pd.concat(sampled_test, ignore_index=True)
    else:
        final_test_df = pd.DataFrame()
    
    # 删除临时字段
    if "_unique_id" in final_train_df.columns:
        final_train_df = final_train_df.drop(columns=["_unique_id"])
    if "_unique_id" in final_test_df.columns:
        final_test_df = final_test_df.drop(columns=["_unique_id"])
    
    # 添加 dataset_name 字段
    if len(final_train_df) > 0:
        final_train_df["dataset_name"] = "erdos"
    if len(final_test_df) > 0:
        final_test_df["dataset_name"] = "erdos"
    
    print(f"\n采样完成!")
    print(f"最终训练集大小: {len(final_train_df)}")
    print(f"最终测试集大小: {len(final_test_df)}")
    
    # 保存结果
    if output_path is None:
        output_path = dataset_path
    else:
        output_path = Path(output_path)
        output_path.mkdir(parents=True, exist_ok=True)
    
    output_train_file = output_path / "erdos_train.parquet"
    output_test_file = output_path / "erdos_test.parquet"
    
    final_train_df.to_parquet(output_train_file, index=False)
    print(f"训练集已保存到: {output_train_file}")
    
    final_test_df.to_parquet(output_test_file, index=False)
    print(f"测试集已保存到: {output_test_file}")
    
    # 打印统计信息
    print(f"\n任务统计:")
    print("训练集:")
    print(final_train_df["task"].value_counts().sort_index())
    print("\n测试集:")
    print(final_test_df["task"].value_counts().sort_index())


def main():
    """主函数"""
    dataset_path = "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-ai-search/guoxiaojun07/datasets/Erdos/data"
    
    # 可以指定输出路径，如果为None则覆盖原文件
    output_path = "/mnt/dolphinfs/ssd_pool/docker/user/hadoop-ai-search/guoxiaojun07/datasets/G2"
    
    sample_subset(
        dataset_path=dataset_path,
        output_path=output_path,
        special_tasks=["node_number", "edge_number", "degree"],
        train_samples_special=20,
        train_samples_other=40,
        test_samples=10,
        seed=42,
    )


if __name__ == "__main__":
    main()
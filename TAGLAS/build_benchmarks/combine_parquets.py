#!/usr/bin/env python3
"""
合并多个数据集的parquet文件：
- 将所有 {dataset}_train.parquet 合并成一个 train.parquet
- 将所有 {dataset}_test.parquet 合并成一个 test.parquet
- 处理字段不一致的情况：保留所有字段的并集，缺失字段填充为空值
"""

import os
import pandas as pd
from pathlib import Path
from typing import List, Set
import argparse


def find_dataset_files(directory: str) -> tuple[List[str], List[str]]:
    """
    在指定目录中查找所有数据集文件
    
    Args:
        directory: 数据集目录路径
        
    Returns:
        (train_files, test_files): 训练文件和测试文件列表
    """
    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(f"目录不存在: {directory}")
    
    # 查找所有train和test文件
    train_files = sorted(directory.glob("*_train.parquet"))
    test_files = sorted(directory.glob("*_test.parquet"))
    
    # 提取数据集名称（去掉_train.parquet或_test.parquet后缀）
    train_datasets = {f.stem.replace("_train", "") for f in train_files}
    test_datasets = {f.stem.replace("_test", "") for f in test_files}
    
    print(f"发现 {len(train_files)} 个训练文件")
    print(f"发现 {len(test_files)} 个测试文件")
    print(f"训练数据集: {sorted(train_datasets)}")
    print(f"测试数据集: {sorted(test_datasets)}")
    
    return [str(f) for f in train_files], [str(f) for f in test_files]


def get_all_columns(file_list: List[str]) -> Set[str]:
    """
    获取所有文件中的字段并集
    
    Args:
        file_list: parquet文件路径列表
        
    Returns:
        所有字段的并集
    """
    all_columns = set()
    for file_path in file_list:
        try:
            df = pd.read_parquet(file_path)
            all_columns.update(df.columns)
            print(f"  {Path(file_path).name}: {len(df.columns)} 个字段, {len(df)} 行")
        except Exception as e:
            print(f"  警告: 无法读取 {file_path}: {e}")
    return all_columns


def align_columns(df: pd.DataFrame, all_columns: Set[str]) -> pd.DataFrame:
    """
    对齐DataFrame的列，缺失的列填充为空值
    
    Args:
        df: 原始DataFrame
        all_columns: 所有需要的列名集合
        
    Returns:
        对齐后的DataFrame
    """
    # 创建缺失的列并填充为空值
    missing_columns = all_columns - set(df.columns)
    for col in missing_columns:
        df[col] = None
    
    # 确保列的顺序一致（按字母顺序排序）
    df = df.reindex(columns=sorted(all_columns))
    return df


def combine_parquet_files(
    directory: str,
    output_dir: str = None,
    train_output: str = "train.parquet",
    test_output: str = "test.parquet",
):
    """
    合并多个数据集的parquet文件
    
    Args:
        directory: 包含数据集文件的目录
        output_dir: 输出目录，如果为None则使用directory
        train_output: 合并后的训练文件名
        test_output: 合并后的测试文件名
    """
    directory = Path(directory)
    if output_dir is None:
        output_dir = directory
    else:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    
    # 查找所有文件
    print("正在查找数据集文件...")
    train_files, test_files = find_dataset_files(directory)
    
    if not train_files and not test_files:
        print("未找到任何数据集文件！")
        return
    
    # 处理训练文件
    if train_files:
        print(f"\n处理训练文件...")
        print("读取文件信息:")
        all_train_columns = get_all_columns(train_files)
        print(f"\n训练集总字段数: {len(all_train_columns)}")
        print(f"字段列表: {sorted(all_train_columns)}")
        
        print("\n合并训练文件...")
        train_dataframes = []
        for file_path in train_files:
            try:
                df = pd.read_parquet(file_path)
                df_aligned = align_columns(df, all_train_columns)
                train_dataframes.append(df_aligned)
                print(f"  ✓ {Path(file_path).name}: {len(df)} 行")
            except Exception as e:
                print(f"  ✗ 错误: 无法处理 {file_path}: {e}")
        
        if train_dataframes:
            combined_train = pd.concat(train_dataframes, ignore_index=True)
            output_train_path = output_dir / train_output
            combined_train.to_parquet(output_train_path, index=False)
            print(f"\n训练集合并完成!")
            print(f"  总行数: {len(combined_train)}")
            print(f"  总字段数: {len(combined_train.columns)}")
            print(f"  已保存到: {output_train_path}")
        else:
            print("\n没有成功读取任何训练文件")
    
    # 处理测试文件
    if test_files:
        print(f"\n处理测试文件...")
        print("读取文件信息:")
        all_test_columns = get_all_columns(test_files)
        print(f"\n测试集总字段数: {len(all_test_columns)}")
        print(f"字段列表: {sorted(all_test_columns)}")
        
        print("\n合并测试文件...")
        test_dataframes = []
        for file_path in test_files:
            try:
                df = pd.read_parquet(file_path)
                df_aligned = align_columns(df, all_test_columns)
                test_dataframes.append(df_aligned)
                print(f"  ✓ {Path(file_path).name}: {len(df)} 行")
            except Exception as e:
                print(f"  ✗ 错误: 无法处理 {file_path}: {e}")
        
        if test_dataframes:
            combined_test = pd.concat(test_dataframes, ignore_index=True)
            output_test_path = output_dir / test_output
            combined_test.to_parquet(output_test_path, index=False)
            print(f"\n测试集合并完成!")
            print(f"  总行数: {len(combined_test)}")
            print(f"  总字段数: {len(combined_test.columns)}")
            print(f"  已保存到: {output_test_path}")
        else:
            print("\n没有成功读取任何测试文件")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="合并多个数据集的parquet文件",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 在当前目录查找并合并所有数据集文件
  python combine_parquets.py /path/to/datasets
  
  # 指定输出目录
  python combine_parquets.py /path/to/datasets --output /path/to/output
  
  # 自定义输出文件名
  python combine_parquets.py /path/to/datasets --train-output combined_train.parquet --test-output combined_test.parquet
        """
    )
    parser.add_argument(
        "--directory",
        type=str,
        default="datasets/GRASP_All",
        help="包含数据集文件的目录路径"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="datasets/GRASP",
        help="输出目录路径（默认与输入目录相同）"
    )
    parser.add_argument(
        "--train-output",
        type=str,
        default="train.parquet",
        help="合并后的训练文件名（默认: train.parquet）"
    )
    parser.add_argument(
        "--test-output",
        type=str,
        default="test.parquet",
        help="合并后的测试文件名（默认: test.parquet）"
    )
    
    args = parser.parse_args()
    
    combine_parquet_files(
        directory=args.directory,
        output_dir=args.output,
        train_output=args.train_output,
        test_output=args.test_output,
    )


if __name__ == "__main__":
    main()
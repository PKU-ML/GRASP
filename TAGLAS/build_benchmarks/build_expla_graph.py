import csv
from datasets import Dataset, load_dataset
import os
import numpy as np
import random
 

root = "datasets/Explain_Graphs"
dataset_name = "explain_graphs"
task_name = "explain_graphs"

save_dir = f"datasets/GRASP_All"
os.makedirs(save_dir, exist_ok=True)

# ['arg1', 'arg2', 'label', 'graph']
example = [
    'Cannabis should be legal.', 
    "It's not a bad thing to make marijuana more available.", 
    'support', 
    '(cannabis; synonym of; marijuana)(legal; causes; more available)(marijuana; capable of; good thing)(good thing; desires; legal)'
]

prompt = """Argument 1: {argument1}
Argument 2: {argument2}
Do argument 1 and argument 2 support or counter each other? Answer with "support" or "counter".

We provide an explanation graph for stance prediction.  
- Nodes: key concepts or entities in the arguments (e.g., 'cannabis', 'marijuana', 'legal').  
- Edges: semantic or causal relationships in triple form (subject; relation; object), e.g.(cannabis; synonym of; marijuana)

The graph shows the reasoning path connecting the two arguments, helping determine their stance. Use the graph to justify your answer:
{graph}
"""

def build_task(train_size, test_size):
    data = []
    with open(f"{root}/{dataset_name}.tsv", 'r', newline='', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter='\t')
        for index, row in enumerate(reader):
            if index == 0:
                continue
            data.append({
                "argument1": row[0],
                "argument2": row[1],
                "label": row[2],
                "graph": row[3],
            })

    size = len(data) # 2766
    print("size", size)

    prompts = []
    answers = []
    tasks = []
    explain_graphs = []
    dataset_names = []
    for index in range(size):
        prompts.append(prompt.format(
            argument1=data[index]["argument1"], 
            argument2=data[index]["argument2"],
            graph=data[index]["graph"],
        ))
        answers.append(data[index]["label"])
        tasks.append(task_name)
        dataset_names.append(dataset_name)
        explain_graphs.append(data[index]["graph"])
        
    dataset = Dataset.from_dict(
        {
            "dataset_name": dataset_names,
            "prompt": prompts,
            "answer": answers,
            "task": tasks,
            "explain_graph": explain_graphs
        }
    )

    random.seed(42)
    np.random.seed(42)
    all_indices = np.arange(len(dataset))
    np.random.shuffle(all_indices)

    train_indices = all_indices[:train_size]
    test_indices = all_indices[train_size: train_size + test_size]

    train_dataset = dataset.select(train_indices)
    test_dataset = dataset.select(test_indices)
    train_df = train_dataset.to_pandas()
    test_df = test_dataset.to_pandas()

    train_df.to_parquet(f"{save_dir}/{dataset_name}_train.parquet", index=False)
    test_df.to_parquet(f"{save_dir}/{dataset_name}_test.parquet", index=False)

    dataset = load_dataset("parquet", data_files={'train': f"{save_dir}/{dataset_name}_train.parquet", 'test': f"{save_dir}/{dataset_name}_test.parquet"})
    dataset = dataset["train"]
    print(dataset[0])


if __name__ == "__main__":
    build_task(train_size=1000, test_size=100)
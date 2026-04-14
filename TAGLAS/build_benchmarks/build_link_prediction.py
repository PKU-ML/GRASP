from TAGLAS import get_dataset
from datasets import Dataset, load_dataset
import os
import torch
import numpy as np
import random

seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)


# fb15k237: TAGData(x=[14541], edge_index=[2, 310116], edge_attr=[237], node_map=[14541], edge_map=[310116], x_original=[14541, 1], edge_attr_original=[237], label=[237], label_map=[310116])
# wn18rr: TAGData(x=[40943], edge_index=[2, 186006], edge_attr=[22], node_map=[40943], edge_map=[186006], x_original=[40943, 1], edge_attr_original=[22], label=[11], label_map=[93003])
# ml1m: TAGData(x=[9923], edge_index=[2, 2000418], edge_attr=[10], node_map=[9923], edge_map=[2000418], label=[5], label_map=[1000209])

dataset_name = "ml1m"
root = "datasets/taglas"
dataset = get_dataset(dataset_name, root=root, to_undirected=True)
data = dataset.data
print(data)
print(data.label)

save_dir = f"datasets/GRASP_All"
os.makedirs(save_dir, exist_ok=True)


prompt_dicts = {
    "fb15k237": (
        "I will give you two entities from a knowledge graph, select the relation from the source entity to the target entity in the following candidates: {labels}\n"
        "The source entity is: {sample_x0}\n"
        "The target entity is: {sample_x1}\n\n"
        "The entities are from {dataset_name}. The source entity index is {x0_index}, and the target entity index is {x1_index}.\n"
    ),
    "wn18rr": (
        "I will give you two words from a wordnet graph, select the relation from the source word to the target word in the following candidates: {labels}\n"
        "The source word is: {sample_x0}\n"
        "The target word is: {sample_x1}\n\n"
        "The words are from {dataset_name}. The source word index is {x0_index}, and the target word index is {x1_index}.\n"
    ),
    "ml1m": (
        "I will give you a movie and a user in a movie rating platform, Predict the user's rating for the movie, where the options are {labels}.\n"
        "{sample_x0}\n"
        "{sample_x1}\n\n"
        "The movie and user are from {dataset_name}. The movie index is {x0_index}, and the user index is {x1_index}\n"
    )
}

replace_dicts = {
    "fb15k237": ["Relation from source entity to target entity: ", "Entity in the knowledge graph."],
    "wn18rr": ["Relation from source word to target word: ", "English word and its description."],
    "ml1m": ["", ""]
}


def generate_train_test_indices(edge_index, train_size, test_size):
    size = edge_index.size(1)
    all_indices = torch.randperm(size)

    train_indices = all_indices[: train_size]
    test_indices = all_indices[train_size: train_size + test_size]

    return train_indices, test_indices


def generate_candidate_labels(all_labels: set, y: str, label_size: int=20):
    assert y in all_labels
    if len(all_labels) <= label_size:
        return list(all_labels)
    all_labels.remove(y)
    candidates = random.sample(list(all_labels), label_size-1)
    candidates.append(y)
    return candidates


def build_dataset(indices, split):
    all_labels = set()
    for idx in indices:
        sample_y = data.edge_attr[data.edge_map[idx]].replace(replace_dicts[dataset_name][0], "")
        all_labels.add(sample_y)

    prompts = []
    answers = []
    tasks = []
    data_sources = []
    edge_indices = []
    for idx in indices:
        edge_index = data.edge_index[:, idx]
        x0_index, x1_index = edge_index
        sample_x0 = data.x[data.node_map[x0_index]].replace(replace_dicts[dataset_name][1], "")
        sample_x1 = data.x[data.node_map[x1_index]].replace(replace_dicts[dataset_name][1], "")
        sample_y = data.edge_attr[data.edge_map[idx]].replace(replace_dicts[dataset_name][0], "")
        if dataset_name == "ml1m":
            sample_y = sample_y.replace("Source user rate the target movie with rating: ", "").replace("Source movie rated by the target user with rating: ", "").strip()
            candidates = ['1', '2', '3', '4', '5']
        else:
            candidates = generate_candidate_labels(all_labels.copy(), sample_y)
        
        prompt = prompt_dicts[dataset_name].format(
            labels=candidates, 
            sample_x0=sample_x0, 
            sample_x1=sample_x1, 
            dataset_name=dataset_name, 
            x0_index=int(x1_index) if dataset_name=="ml1m" and "user" in sample_x0.lower() else int(x0_index), 
            x1_index=int(x0_index) if dataset_name=="ml1m" and "user" in sample_x0.lower() else int(x1_index), 
        )

        prompts.append(prompt)
        answers.append(sample_y.strip())
        tasks.append("link_prediction")
        data_sources.append(dataset_name)
        edge_indices.append((int(edge_index[1]), int(edge_index[0])) if dataset_name=="ml1m" and "user" in sample_x0.lower() else (int(edge_index[0]), int(edge_index[1])))

    dataset = Dataset.from_dict(
        {
            "prompt": prompts,
            "answer": answers,
            "task": tasks,
            "dataset_name": data_sources,
            "edge_index": edge_indices
        }
    )

    df = dataset.to_pandas()
    df.to_parquet(f"{save_dir}/{dataset_name}_{split}.parquet", index=False)


train_size = 1000
test_size = 200
train_indices, test_indices = generate_train_test_indices(data.edge_index, train_size=train_size, test_size=test_size)
build_dataset(train_indices, "train")
build_dataset(test_indices, "test")

dataset = load_dataset("parquet", data_files={'train': f"{save_dir}/{dataset_name}_train.parquet", 'test': f"{save_dir}/{dataset_name}_test.parquet"})
dataset = dataset["train"]
for i in range(5):
    print(dataset[i])
    print()



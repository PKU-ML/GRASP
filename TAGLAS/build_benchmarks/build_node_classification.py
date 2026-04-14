from TAGLAS import get_dataset
from datasets import Dataset, load_dataset
import os
import torch
import numpy as np
import random
 
# cora: TAGData(edge_index=[2, 10556], edge_attr=[1], edge_map=[10556], x_original=[2708, 1433], node_map=[2708], x=[2708], label=[9], label_map=[2708]) 
# pubmed: TAGData(edge_index=[2, 88648], edge_attr=[1], edge_map=[88648], x_original=[19717, 500], node_map=[19717], x=[19717], label=[5], label_map=[19717])
# arxiv: TAGData(x=[169343], edge_index=[2, 2315598], edge_attr=[1], node_year=[169343, 1], node_map=[169343], edge_map=[2315598], x_original=[169343, 128], label=[42], label_map=[169343]) 
# wikics: TAGData(x=[11701], edge_index=[2, 431726], edge_attr=[1], node_map=[11701], edge_map=[431726], x_original=[11701, 300], label=[10], label_map=[11701])
# products: TAGData(x=[54025], edge_index=[2, 144638], edge_attr=[1], node_map=[54025], edge_map=[144638], x_original=[54025, 100], label=[47], label_map=[54025])

root = "datasets/taglas"
dataset_name = "cora"
dataset = get_dataset(dataset_name, root=root)
data = dataset.data
print(data)
print(data.label)

save_dir = f"datasets/GRASP_All"
os.makedirs(save_dir, exist_ok=True)

prompt_dicts = {
    "cora": "I will give you the title and abstract of an academic paper, choose its category from: {labels}",
    "pubmed": "I will give you the title and abstract of an academic paper, choose its category from: {labels}",
    "arxiv": "I will give you the title and abstract of an academic paper, choose its category from: {labels}",
    "wikics": "I will give you a Wikipedia with descriptions, choose its category from {labels}",
    "products": "I will give you an Amazon products with descriptions, choose its category from {labels}"
}

neighbor_dicts = {
    "cora": ["Co-citation paper information:", "{hop_index}-hop co-citation paper information:", "Paper Index {idx_int}: {node_info}\n"],
    "pubmed": ["Co-citation paper information:", "{hop_index}-hop co-citation paper information:", "Paper Index {idx_int}: {node_info}\n"],
    "arxiv": ["Co-citation paper information:", "{hop_index}-hop co-citation paper information:", "Paper Index {idx_int}: {node_info}\n"],
    "wikics": ["Entries that have page links with the target entry:", "{hop_index}-hop linked Wikipedia entries information:", "Entry Index {idx_int}: {node_info}\n"],
    "products": ["Co-purchase products information:", "{hop_index}-hop co-purchase products information:", "Product Index {idx_int}: {node_info}\n"],
}

label_dicts = {
    "cora": ['Rule Learning', 'Neural Networks', 'Case-Based', 'Genetic Algorithms', 'Theory', 'Reinforcement Learning', 'Probabilistic Methods'],
    "pubmed": ['Experimental', 'Type 1', 'Type 2'],
    "arxiv": ['Numerical Analysis', 'Multimedia', 'Logic in Computer Science', 'Computers and Society', 'Cryptography and Security', 'Distributed, Parallel, and Cluster Computing', 'Human-Computer Interaction', 'Computational Engineering, Finance, and Science', 'Networking and Internet Architecture', 'Computational Complexity', 'Artificial Intelligence', 'Multiagent Systems', 'General Literature', 'Neural and Evolutionary Computing', 'Symbolic Computation', 'Hardware Architecture', 'Computer Vision and Pattern Recognition', 'Graphics', 'Emerging Technologies', 'Systems and Control', 'Computational Geometry', 'Other Computer Science', 'Programming Languages', 'Software Engineering', 'Machine Learning', 'Sound', 'Social and Information Networks', 'Robotics', 'Information Theory', 'Performance', 'Computation and Language', 'Information Retrieval', 'Mathematical Software', 'Formal Languages and Automata Theory', 'Data Structures and Algorithms', 'Operating Systems', 'Computer Science and Game Theory', 'Databases', 'Digital Libraries', 'Discrete Mathematics'],
    "wikics": ['computational linguistics', 'databases', 'operating systems', 'computer architecture', 'computer security', 'internet protocols', 'computer file systems', 'distributed computing architecture', 'web technology', 'programming language topics'],
    "products": ['Home & Kitchen', 'Health & Personal Care', 'Beauty', 'Sports & Outdoors', 'Books', 'Patio, Lawn & Garden', 'Toys & Games', 'CDs & Vinyl', 'Cell Phones & Accessories', 'Grocery & Gourmet Food', 'Arts, Crafts & Sewing', 'Clothing, Shoes & Jewelry', 'Electronics', 'Movies & TV', 'Software', 'Video Games', 'Automotive', 'Pet Supplies', 'Office Products', 'Industrial & Scientific', 'Musical Instruments', 'Tools & Home Improvement', 'Magazine Subscriptions', 'Baby Products', 'label 25', 'Appliances', 'Kitchen & Dining', 'Collectibles & Fine Art', 'All Beauty', 'Luxury Beauty', 'Amazon Fashion', 'Computers', 'All Electronics', 'Purchase Circles', 'MP3 Players & Accessories', 'Gift Cards', 'Office & School Supplies', 'Home Improvement', 'Camera & Photo', 'GPS & Navigation', 'Digital Music', 'Car Electronics', 'Baby', 'Kindle Store', 'Buy a Kindle', 'Furniture & decoration', '#508510']
}

source_dicts = {
    "cora": "The paper is from {dataset_name}, and the paper index is {i}.",
    "pubmed": "The paper is from {dataset_name}, and the paper index is {i}.",
    "arxiv": "The paper is from {dataset_name}, and the paper index is {i}.",
    "wikics": "The entry is from {dataset_name}, and the entry index is {i}.",
    "products": "The product is from {dataset_name}, and the product index is {i}.",
}


def query_neighbor_information(node_index: int, data_source: str, k: int):
    row, col = data.edge_index
    current_nodes = torch.tensor([node_index], dtype=row.dtype, device=row.device)
    
    visited = torch.zeros(data.num_nodes, dtype=torch.bool, device=row.device)
    visited[node_index] = True
    
    neighbor_information = ""
    hop_index = 1
    for hop in range(k):
        out_mask = torch.isin(row, current_nodes)
        in_mask = torch.isin(col, current_nodes)
        next_neighbors = torch.cat([col[out_mask], row[in_mask]]).unique()

        # Mark new neighbors as visited and filter them
        new_neighbors_mask = ~visited[next_neighbors]
        next_neighbors = next_neighbors[new_neighbors_mask]
        
        if next_neighbors.numel() == 0:
            break

        visited[next_neighbors] = True

        valid_neighbors = next_neighbors[next_neighbors != node_index]
        
        # Directly output the neighbors' information instead of storing them all
        neighbor_information += "\n" + neighbor_dicts[dataset_name][1].format(hop_index=hop_index) + "\n"
        for idx in valid_neighbors:
            idx_int = int(idx.item())
            node_info = data.x[data.node_map[idx_int]]
            neighbor_information += neighbor_dicts[dataset_name][2].format(idx_int=idx_int, node_info=node_info) + "\n" 
        
        hop_index += 1
        current_nodes = next_neighbors.unique()

    return neighbor_information

def build_dataset(k: int):
    prompts = []
    answers = []
    tasks = []
    data_sources = []
    node_indices = []

    size = len(data.x)
    for i in range(size):
        sample_x = data.x[data.node_map[i]]
        sample_y = data.label[data.label_map[i]]

        if k > 0:
            neighbor_information = query_neighbor_information(node_index=i, data_source=dataset_name, k=k)
            sample_x += "\n\n" + neighbor_dicts[dataset_name][0] + "\n" + neighbor_information

        prompts.append(
            prompt_dicts[dataset_name].format(labels=label_dicts[dataset_name]) + "\n\n" + sample_x + "\n\n" + source_dicts[dataset_name].format(dataset_name=dataset_name, i=i) + "\n\n"
        )
        answers.append(sample_y.strip())
        tasks.append("node_classification")
        data_sources.append(dataset_name)
        node_indices.append(int(i))

    dataset = Dataset.from_dict(
        {
            "prompt": prompts,
            "answer": answers,
            "task": tasks,
            "dataset_name": data_sources,
            "node_index": node_indices
        }
    )

    random.seed(42)
    np.random.seed(42)
    all_indices = np.arange(len(dataset))
    np.random.shuffle(all_indices)
    
    train_size = 1000
    test_size = 200
    train_indices = all_indices[: train_size]
    test_indices = all_indices[train_size: train_size + test_size]

    train_dataset = dataset.select(train_indices)
    test_dataset = dataset.select(test_indices)
    train_df = train_dataset.to_pandas()
    test_df = test_dataset.to_pandas()

    train_df.to_parquet(f"{save_dir}/{dataset_name}_train.parquet", index=False)
    test_df.to_parquet(f"{save_dir}/{dataset_name}_test.parquet", index=False)

    # Show examples of the saved dataset.
    dataset = load_dataset("parquet", data_files={'train': f"{save_dir}/{dataset_name}_train.parquet", 'test': f"{save_dir}/{dataset_name}_test.parquet"})
    dataset = dataset["train"]
    print(dataset[0])


if __name__ == "__main__":
    build_dataset(k=0)
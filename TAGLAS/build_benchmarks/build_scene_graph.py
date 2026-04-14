from datasets import Dataset, load_dataset
import os
import numpy as np
import random
import json


dataset_name = "scene_graphs"
root = "datasets/Scene_Graphs"
save_dir = f"datasets/GRASP_All"
os.makedirs(save_dir, exist_ok=True)

example_sgqa = {
    "data_id": "19cc4e42-39bb-41f9-b9de-9f2940eed6a2", 
    "doc_index": 2, 
    "text_part_index": 9, 
    "context_graphs": [
        [["pick-up", "with", "hand1"], ["pick-up", "with", "hand2"], ["mop-stick", "from", "floor"], ["person", "verb", "pick-up"], ["pick-up", "dobj", "mop-stick"]], 
        [["sweep", "with", "hand1"], ["sweep", "with", "hand2"], ["sweep", "with", "mop-stick"], ["sweep", "dobj", "floor"], ["sweep", "in", "car"], ["person", "verb", "sweep"]], 
        [["close", "with", "hand1"], ["close", "dobj", "door"], ["person", "verb", "close"]], 
        [["place", "with", "hand2"], ["place", "dobj", "mop-stick"], ["place", "on", "floor"], ["person", "verb", "place"]], 
        [["open", "dobj", "door"], ["open", "with", "hand2"], ["person", "verb", "open"]], 
        [["put", "dobj", "cloth"], ["put", "inside", "car"], ["put", "with", "hand1"], ["person", "verb", "put"]], 
        [["person", "verb", "move"], ["move", "to", "cabinet"]], 
        [["open", "dobj", "cabinet"], ["open", "with", "hand1"], ["person", "verb", "open"]], 
        [["pick-up", "with", "hand1"], ["pick-up", "dobj", "cloth"], ["person", "verb", "pick-up"]], 
        [["move", "to", "wall"], ["hand1", "in", "cloth"], ["move", "with", "hand1"], ["person", "verb", "move"]],
        [["pick", "with", "hand2"], ["pick", "from", "wall"], ["person", "verb", "pick"], ["pick", "dobj", "mop-stick"]]], 
    "qa_pairs": [
        {"Q": "What object was picked up before sweeping the floor?", "A": "mop-stick"}, 
        {"Q": "Which location did the person interact with after using the cloth?", "A": "wall"}, 
        {"Q": "What object was handled immediately after opening the cabinet?", "A": "cloth"}, 
        {"Q": "Which item was placed inside the car after door interaction?", "A": "cloth"}, 
        {"Q": "What was the final object picked from the wall?", "A": "mop-stick"}
    ]
}
example_sgds = {
    "target_sentence": "This step was repeated to achieve the desired consistency.", 
    "position": 1, 
    "variations": [
        "This step was skipped to avoid achieving the desired consistency.", 
        "This step was repeated to achieve the desired consistency.", 
        "This step was repeated to disrupt the desired consistency.", 
        "This step was altered to prevent the desired consistency.", 
        "This step was ignored to ensure the undesired consistency."
    ], 
    "triplet": [
        ["roll", "dobj", "dough"], 
        ["roll", "with", "roller"], 
        ["roll", "with", "hand1"], 
        ["roll", "with", "hand2"], 
        ["person", "verb", "roll"]
    ], 
    "context_graphs": [
        [["pick-up", "dobj", "spatula"], ["pick-up", "with", "hand1"], ["person", "verb", "pick-up"]], 
        [["mix", "dobj", "contents"], ["contents", "of", "bowl"], ["mix", "with", "spatula"], ["mix", "with", "hand1"], ["person", "verb", "mix"]], 
        [["put-down", "dobj", "spatula"], ["put-down", "with", "hand1"], ["person", "verb", "put-down"]], 
        [["knead", "dobj", "dough"], ["knead", "with", "hand1"], ["knead", "with", "hand2"], ["person", "verb", "knead"]], 
        [["knead", "dobj", "dough"], ["knead", "with", "hand1"], ["knead", "with", "hand2"], ["person", "verb", "knead"]], 
        [["knead", "dobj", "dough"], ["knead", "with", "hand1"], ["knead", "with", "hand2"], ["person", "verb", "knead"]], 
        [["pick-up", "dobj", "roller"], ["pick-up", "with", "hand1"], ["pick-up", "with", "hand2"], ["person", "verb", "pick-up"]], 
        [["roll", "dobj", "dough"], ["roll", "with", "roller"], ["roll", "with", "hand1"], ["roll", "with", "hand2"], ["person", "verb", "roll"]]
    ]
}

prompt_sgds = """You are an AI that analyzes a Scene Graph based on the context and select the best text description of it among the given candidates.

The input concludes: 
    - Context: A list of scene graphs representing the preceding context.
        - Each graph is composed of a set of triplets `[node1, edge, node2]`. `node1` and `node2` are one of person, action, object and hand. `edge` represents the relationship between them (e.g., `verb`, `dobj`, `from`, `with`).
    - Target Scene Graph: A set of triplets that should be described into text correctly.
    - Description Candidates: Candidates of sentence descriptions of the Target Scene Graph based on the Context.

Key rules of edges in a triplet:
    - `verb` describes the action performed by `person`.
    - `dobj` links the action to its direct object (`node2`).
    - Other edges like `from` and `with` describe spatial relationships between nodes.

Task:
    - Determine which description best matches the Target Scene Graph.

Input:
- Context: {context}
- Target Scene Graph: {triplet}
- Description Candidates: {sentences}
"""

prompt_sgqa = """
You are a highly advanced language model specialized in answering questions based on a given scene graph and question. 
Ensure that your answer is concise, accurate, and matches the format exactly.

The input concludes: 
    - Context: A list of scene graphs representing the preceding context.
        - Each graph is composed of a set of triplets `[node1, edge, node2]`. `node1` and `node2` are one of person, action, object and hand. `edge` represents the relationship between them (e.g., `verb`, `dobj`, `from`, `with`).
    - Question: A question related to the scene graph.

Key rules of edges in a triplet:
    - `verb` describes the action performed by `person`.
    - `dobj` links the action to its direct object (`node2`).
    - Other edges like `from` and `with` describe spatial relationships between nodes.

Task:
    - Analyze the scene graph and provide the correct answer in a single word. 

Input:
- Scene Graph: {scene_graph}
- Question: {question}
"""


def build_sgqa_task(train_size, test_size):
    task_name = "sgqa"
    data = []
    with open(f"{root}/{task_name}.jsonl", "r") as f:
        for line in f:
            raw_data = json.loads(line)
            qa_pairs = raw_data["qa_pairs"]
            for qa in qa_pairs:
                data.append({
                    "context_graphs": raw_data["context_graphs"],
                    "question": qa["Q"],
                    "answer": qa["A"]
                })
    size = len(data)
    print(size)
    assert train_size + test_size <= size

    prompts = []
    answers = []
    tasks = []
    context_graphs = []
    dataset_names = []
    for index in range(size):
        prompts.append(prompt_sgqa.format(scene_graph=data[index]["context_graphs"], question=data[index]["question"]))
        answers.append(data[index]["answer"])
        tasks.append(task_name)
        dataset_names.append(dataset_name)
        context_graphs.append(data[index]["context_graphs"])
    
    dataset = Dataset.from_dict(
        {
            "prompt": prompts,
            "answer": answers,
            "task": tasks,
            "context_graphs": context_graphs,
            "dataset_name": dataset_names
        }
    )

    random.seed(42)
    np.random.seed(42)
    all_indices = np.arange(len(dataset))
    np.random.shuffle(all_indices)

    train_indices = all_indices[:train_size]
    test_indices = all_indices[train_size: train_size+test_size]

    train_dataset = dataset.select(train_indices)
    test_dataset = dataset.select(test_indices)
    train_df = train_dataset.to_pandas()
    test_df = test_dataset.to_pandas()

    train_df.to_parquet(f"{save_dir}/{dataset_name}_{task_name}_train.parquet", index=False)
    test_df.to_parquet(f"{save_dir}/{dataset_name}_{task_name}_test.parquet", index=False)

    # dataset = load_dataset(save_dir)
    dataset = load_dataset("parquet", data_files={'train': f"{save_dir}/{dataset_name}_{task_name}_train.parquet", 'test': f"{save_dir}/{dataset_name}_{task_name}_test.parquet"})
    dataset = dataset["train"]
    print(dataset[0])


def build_sgds_task(train_size, test_size):
    task_name = "sgds"
    data = []
    with open(f"{root}/{task_name}.jsonl", "r") as f:
        for line in f:
            raw_data = json.loads(line)
            data.append({
                "target_sentence": raw_data["target_sentence"],
                "variations": raw_data["variations"],
                "context_graphs": raw_data["context_graphs"],
                "triplet": raw_data["triplet"],
                "answer": raw_data["variations"][int(raw_data["position"])]
            })
    size = len(data)
    print(size)
    assert train_size + test_size <= size
    
    prompts = []
    answers = []
    tasks = []
    context_graphs = []
    dataset_names = []
    for index in range(size):
        assert data[index]["target_sentence"] == data[index]["answer"]
        prompts.append(prompt_sgds.format(
            context = data[index]["context_graphs"],
            triplet = data[index]["triplet"],
            sentences = data[index]["variations"]
        ))
        answers.append(data[index]["answer"])
        tasks.append(task_name)
        context_graphs.append(data[index]["context_graphs"])
        dataset_names.append(dataset_name)

    dataset = Dataset.from_dict(
        {
            "prompt": prompts,
            "answer": answers,
            "task": tasks,
            "context_graphs": context_graphs,
            "dataset_name": dataset_names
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

    train_df.to_parquet(f"{save_dir}/{dataset_name}_{task_name}_train.parquet", index=False)
    test_df.to_parquet(f"{save_dir}/{dataset_name}_{task_name}_test.parquet", index=False)

    dataset = load_dataset("parquet", data_files={'train': f"{save_dir}/{dataset_name}_{task_name}_train.parquet", 'test': f"{save_dir}/{dataset_name}_{task_name}_test.parquet"})
    dataset = dataset["train"]
    print(dataset[0])



if __name__ == "__main__":
    build_sgqa_task(train_size=400, test_size=100)
    build_sgds_task(train_size=50, test_size=200)






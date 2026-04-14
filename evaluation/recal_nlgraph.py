import json
import os
import argparse
import re
import ast
import datasets
import networkx as nx
from collections import deque, defaultdict
from math_utils import remove_boxed, last_boxed_only_string
from string_utils import strip_string


QUERY_TEMPLATE = """
{instruction}

Solve the above problem efficiently and clearly.
The last line of your response should be of the following format: 'Therefore, the final answer is: <answer>{{ANSWER}}</answer> (without quotes), where ANSWER is just the final number or expression that solves the problem.
Think step by step before answering.
""".strip()


def extract_answer(solution_str, model_name):
    if 'graphwiz' in model_name.lower():
        last_index = solution_str.rfind("###")
        generated_answer = solution_str[last_index + 3:].replace(".", "").strip() if last_index != -1 else None
    else:
        answer_pattern = r"<answer>(.*?)</answer>"
        generated_answer = re.search(answer_pattern, solution_str, re.DOTALL)
        generated_answer = generated_answer.group(1) if generated_answer else None
    
    if generated_answer is None:
        pattern = r"(?:the (?:final )?answer is\s*)(.*)"
        match = re.search(pattern, solution_str, re.IGNORECASE)
        if match:
            generated_answer = match.group(1).strip()
            generated_answer = generated_answer.replace(":", "").replace("\\n", "").replace(".", "")
        else:
            generated_answer = None
    return generated_answer


def extract_answer_soft(solution_str):
    answer_pattern = r"<answer>(.*?)</answer>"
    match = re.search(answer_pattern, solution_str, re.DOTALL)
    answer_content = match.group(1) if match else None
    if answer_content is None:
        answer_pattern = re.compile(r'Therefore, the final answer is:\s*(.+)', re.IGNORECASE | re.DOTALL)
        match = answer_pattern.search(solution_str)
        answer_content = match.group(1).strip() if match else None
    if answer_content:
        possible_ans = last_boxed_only_string(answer_content)
        if possible_ans:
            answer_content = strip_string(remove_boxed(possible_ans)) 
    return answer_content


def extract_last_num(text: str) -> float:
    text = re.sub(r"(\d),(\d)", "\g<1>\g<2>", text)  # 处理形如 123,456
    res = re.findall(r"(\d+(\.\d+)?)", text)  # 匹配 123456.789
    if len(res) > 0:
        num_str = res[-1][0]
        return float(num_str)
    else:
        return 0.0


def construct_graph(nodes, edges, directed):
    G = nx.DiGraph() if directed == "directed" else nx.Graph()
    
    # 如果 nodes 是字符串，先解析它
    if isinstance(nodes, str):
        nodes = ast.literal_eval(nodes)
    
    # 确保 nodes 是列表或可迭代对象
    if not isinstance(nodes, (list, tuple, set)):
        nodes = [nodes]
    
    # 确保所有节点都是整数类型（统一类型）
    nodes = [int(n) for n in nodes]
    G.add_nodes_from(nodes)

    # 如果 edges 是字符串，先解析它
    if isinstance(edges, str):
        edges = ast.literal_eval(edges)
    
    # 确保 edges 是列表
    if not isinstance(edges, list):
        edges = list(edges)
    
    # 确保边的节点也是整数类型
    if len(edges) > 0:
        if len(edges[0]) == 2:
            edges = [(int(u), int(v)) for u, v in edges]
            G.add_edges_from(edges)
        else:
            # 处理带权边的情况
            edges = [(int(u), int(v), w) for u, v, *w in edges]
            G.add_weighted_edges_from(edges)
    
    return G


def convert_int_to_set(string):
    if string and string.isdigit():
        return f'[{string}]'
    return string


def is_a_list_tuple(obj):
    return obj and type(obj) in [list, tuple]


def is_valid_node_set(node_set):
    if is_a_list_tuple(node_set):
        for ele in node_set:
            if type(ele) != int:
                return False
        return True
    return False


def is_valid_topological_sort(graph, node_set):    
    # 确保节点类型一致（转换为整数）
    node_set = [int(n) for n in node_set]
    graph_nodes = [int(n) for n in graph.nodes()]
    
    if set(node_set) != set(graph_nodes):
        print(f"set(node_set) != set(graph.nodes()): {set(node_set)} ; {set(graph_nodes)}")
        return False
    
    position = {node: idx for idx, node in enumerate(node_set)}
    for u, v in graph.edges():
        u, v = int(u), int(v)  # 确保边的节点也是整数类型
        if u not in position or v not in position:
            print(f"边 ({u}, {v}) 中的节点不在 node_set 中")
            return False
        if position[u] >= position[v]:
            print(f"position[u] >= position[v]: {u}: {position[u]}; {v}: {position[v]}")
            return False
    return True


def is_valid_hamiltonian_path(graph, node_set):
    if set(node_set) != set(graph.nodes()):
        return False
    
    if len(node_set) != len(set(node_set)):
        counts = {}
        duplicates = []
        for node in node_set:
            counts[node] = counts.get(node, 0) + 1
            if counts[node] > 1:
                duplicates.append(node)
        return False
    
    for i in range(len(node_set) - 1):
        if not graph.has_edge(node_set[i], node_set[i+1]):
            return False
    return True


def is_valid_shortest_path(graph, path, source, target):    
    if not path or path[0] != source or path[-1] != target:
        return False
    
    for i in range(len(path) - 1):
        if not graph.has_edge(path[i], path[i + 1]):
            return False
    
    path_length = sum(graph[path[i]][path[i + 1]].get('weight', 1) for i in range(len(path) - 1))
    shortest_length = nx.shortest_path_length(graph, source=source, target=target, weight='weight')
    return path_length == shortest_length


def verify_correctness_nlgraph(task, truth, predict, model_name, nodes, edges, directed, start_node, end_node):    
    golden_answer = truth.strip()
    if 'g1' in model_name.lower():
        generated_answer = extract_answer_soft(predict)
    else:
        generated_answer = extract_answer(predict, model_name)
    
    if not generated_answer or not golden_answer:
        correct = False
        return correct, generated_answer

    # Yes or No
    if task in ["connectivity", "cycle"]:
        correct = golden_answer.lower() == generated_answer.lower()
        return correct, generated_answer

    # Integer number
    if task in ["flow"]:
        try:
            generated_answer = int(generated_answer)
        except Exception as e:
            correct = False
            print(f"Integer conversion errors {e}: {generated_answer}, {golden_answer}")
            return correct, generated_answer
        correct = (generated_answer == int(golden_answer))
        return correct, generated_answer

    # Unordered edge set
    if task in ["gnn", "matching"]:
        golden_list = list(ast.literal_eval(golden_answer))
        golden_list = sorted([sorted(sublist) for sublist in golden_list])

        try:
            generated_list = list(ast.literal_eval(convert_int_to_set(generated_answer)))
        except Exception as e:
            correct = False
            print(f"List conversion errors {e}: {generated_answer}, {golden_answer}")
            return correct, generated_answer
        
        try:
            generated_list = sorted([sorted(sublist) for sublist in generated_list])
            correct = (golden_list == generated_list)
        except Exception as e:
            correct = False
            print(f"List conversion errors {e}: {generated_answer}, {golden_answer}")
            return correct, generated_answer
        return correct, generated_answer
    
    # Not unique answer
    if task in ["hamilton", "shortest_path", "topology"]:
        golden_list = list(ast.literal_eval(golden_answer))
        graph = construct_graph(nodes, edges, directed)
        try:
            generated_list = list(ast.literal_eval(convert_int_to_set(generated_answer)))
        except Exception as e:
            correct = False
            print(f"List conversion errors {e}: {generated_answer}, {golden_answer}")
            return correct, generated_answer
        
        if not is_valid_node_set(generated_list):
            correct = False
            return correct, generated_answer

        try:
            if task == "topology":
                if generated_list == golden_list:
                    return True, generated_answer
                correct = is_valid_topological_sort(graph, generated_list)
                return correct, generated_answer
            
            if task == "hamilton":
                correct = is_valid_hamiltonian_path(graph, generated_list)
                return correct, generated_answer
            
            if task == "shortest_path":
                correct = is_valid_shortest_path(graph, generated_list, start_node, end_node)
                return correct, generated_answer

        except Exception as e:
            correct = False
            print(f"Verifier errors {e}: {generated_answer}, {golden_answer}")
            return correct, generated_answer
        
        raise NotImplementedError

    raise NotImplementedError


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluating acc")
    parser.add_argument('--model', type=str, default='Qwen3-4B-Thinking-2507')
    parser.add_argument('--dataset_name', type=str, default='NLGraph')

    args = parser.parse_args()
    print(args)

    result_path = "eval_results/"
    save_path = os.path.join(result_path, args.dataset_name, f'{args.model.split("/")[-1]}_eval_result.json')
    with open(save_path, 'r') as f:
        results = json.load(f)

    dataset = datasets.load_dataset(f"datasets/NLGraph", split="test")
    prompts = dataset['prompt']
    answers = dataset['answer']
    tasks = dataset['task']

    dataset_size = len(prompts)
    print(f"Test number: {dataset_size}")

    final_results = []
    for index, result in enumerate(results):
        correct, generated_answer = verify_correctness_nlgraph(
            task=tasks[index],
            truth=answers[index],
            predict=result['generation'],
            model_name=args.model,
            nodes=dataset["nodes"][index],
            edges=dataset["edges"][index],
            directed=bool(dataset["direction"][index]),
            start_node=dataset["start_node"][index],
            end_node=dataset["end_node"][index],
        )
        final_results.append({
            'task': tasks[index],
            'query': prompts[index],
            'golden_answer': answers[index],
            'generated_answer': generated_answer,
            'generation': result['generation'],
            'correct': correct
        })

    correct_n = 0
    task_result = defaultdict(list)
    for result in final_results:
        correct_n += result['correct']
        task_result[result['task']].append(result['correct'])
    acc = correct_n / len(results)
    for k, v in task_result.items():
        task_result[k] = sum(v) / len(v)
    
    print(f"Accuracy: {acc * 100:.2f}%")
    for k, v in task_result.items():
        print(f"{k}: {v * 100:.2f}")
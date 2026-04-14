import json
import os
import argparse
import re
import ast
import argparse
import networkx as nx
from collections import defaultdict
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


def construct_graph(s):
    edge_pattern = r'\((\d+)->(\d+)\)'
    edges = re.findall(edge_pattern, s)
    edges = [(int(u), int(v)) for u, v in edges]
    graph = nx.DiGraph()
    graph.add_edges_from(edges)
    return graph


def convert_int_to_set(string):
    if string and type(string) == str and string.isdigit():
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
    if not is_valid_node_set(node_set):
        return False
    
    if set(node_set) != set(graph.nodes()):
        return False
    
    position = {node: idx for idx, node in enumerate(node_set)}
    for u, v in graph.edges():
        if position[u] >= position[v]:
            return False
    return True


def verify_correctness_graphwiz(task, prompt, truth, predict, model_name):    
    golden_answer = truth.replace("###", "").strip()
    if 'g1' in model_name.lower():
        generated_answer = extract_answer_soft(predict)
    else:
        generated_answer = extract_answer(predict, model_name)
    
    if not generated_answer or not golden_answer:
        correct = False

    elif task in ['cycle', 'connectivity', 'hamilton', 'substructure', 'bipartite']:
        correct = golden_answer.lower() == generated_answer.lower()

    elif task in ['flow', 'shortest', 'triangle']:
        golden_answer = extract_last_num(golden_answer)
        generated_answer = extract_last_num(generated_answer)
        correct = True if abs(golden_answer- generated_answer) < 1e-2 else False

    elif task == 'topology':
        golden_set = list(ast.literal_eval(golden_answer))[0]
        graph = construct_graph(prompt)
        try:
            answer_set = list(ast.literal_eval(convert_int_to_set(generated_answer)))
            correct = is_valid_topological_sort(graph, answer_set)
        except:
            print(f'Node list conversion errors {generated_answer}, {golden_answer}')
            correct = False
    else:
        raise ValueError

    return correct, generated_answer


def answer_format(task):
    if task in ['cycle', 'connectivity', 'hamilton', 'substructure', 'bipartite']:
        return "\nYour answer should be Yes or No."
    if task in ['flow', 'shortest', 'triangle']:
        return "\nYou need to format your answer as a float number."
    if task == 'topology':
        return "\nYou need to format your answer as a list of nodes, e.g., [node-1, node-2, ..., node-n]."
    raise ValueError


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluating acc")
    parser.add_argument('--model', type=str, default='Qwen3-4B-Thinking-2507')
    parser.add_argument('--dataset_name', type=str, default='Graphwiz')

    args = parser.parse_args()
    print(args)

    result_path = 'eval_results'
    result_path = os.path.join(result_path, args.dataset_name, f'{args.model.split("/")[-1]}')
        
    final_results = []
    for index, task in enumerate(['topology', 'cycle', 'connectivity', 'flow', 'bipartite', 'hamilton', 'shortest', 'substructure', 'triangle']):
        save_name = os.path.join(result_path, f"{task}_eval_result.json")
        results = []
        with open(save_name, "r") as f:
            results = json.load(f)

        for index, result in enumerate(results):
            correct, generated_answer = verify_correctness_graphwiz(task=result['task'],
                                                                    prompt=result['query'],
                                                                    truth=result['golden_answer'],
                                                                    predict=result['generation'],
                                                                    model_name=args.model)
            final_results.append({
                'task': result['task'],
                'query': result['query'],
                'golden_answer': result['golden_answer'],
                'generated_answer': generated_answer,
                'generation': result['generation'],
                'correct': correct
            })

    correct_n = 0
    task_result = defaultdict(list)
    for result in final_results:
        correct_n += result['correct']
        task_result[result['task']].append(result['correct'])
    acc = correct_n / len(final_results)
    for k, v in task_result.items():
        task_result[k] = sum(v) / len(v)
    
    print(f"Accuracy: {acc * 100:.2f}%")
    for k, v in task_result.items():
        print(f"{k}: {v * 100:.2f}")
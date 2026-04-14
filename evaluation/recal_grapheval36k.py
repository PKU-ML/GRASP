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


def sort_list(list_example):
    try:
        if len(list_example) and type(list_example[0]) == list:
            # [
            #   [[5,6], [4,3]],
            #   [[2,1], [7,8]]
            # ]
            if len(list_example[0]) and type(list_example[0][0]) == list:
                new_list_example = []
                for first in list_example:
                    tmp = []
                    for second in first:
                        tmp.append(sorted(second))
                    new_list_example.append(tmp)
                list_example = new_list_example
            list_example = [sorted(sublist) for sublist in list_example]
        list_example = sorted(list_example)
        return list_example
    except:
        return None
        

def verify_correctness_graphinstruct(truth, predict, model_name):    
    golden_answer = truth
    if "g1" in model_name.lower():
        generated_answer = extract_answer_soft(predict)
    else:
        generated_answer = extract_answer(predict, model_name)
    
    if not generated_answer or not golden_answer:
        correct = False
        return correct, generated_answer
    
    if type(truth) == str:
        truth = ast.literal_eval(truth)
    
    sorted_truth = sort_list(truth)

    try:
        generated_list = ast.literal_eval(generated_answer)
    except:
        correct = False
        print(f"List conversion error: {generated_answer}")
        return correct, generated_answer
    
    sorted_predict = sort_list(generated_list)
    if not sorted_predict:
        correct = False
        print(f"List sort error: {generated_answer}")
        return correct, generated_answer
    
    correct = sorted_truth == sorted_predict
    return correct, generated_answer



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluating acc")
    parser.add_argument('--model', type=str, default='Qwen3-4B-Thinking-2507')
    parser.add_argument('--dataset_name', type=str, default='GraphEval36KNew')

    args = parser.parse_args()
    print(args)

    result_path = "eval_results"
    result_path = os.path.join(result_path, args.dataset_name, f'{args.model.split("/")[-1]}.json')
    with open(result_path, 'r') as f:
        results = json.load(f)

    raw_path = "datasets/GraphEval36KNew/leetcode_graph.jsonl"
    samples = []
    with open(raw_path, "r") as f:
        for line in f:
            data = json.loads(line)
            samples.append(data)

    dataset_size = len(samples)
    print(f"Test number: {dataset_size}")

    final_results = []
    for index, result in enumerate(results):
        correct, generated_answer = verify_correctness_graphinstruct(
            truth=samples[index]['answer'],
            predict=result['result'],
            model_name=args.model,
        )
        final_results.append({
            'task': samples[index]["leetcode_index"],
            'query':samples[index]["prompt"],
            'golden_answer': samples[index]["answer"],
            'generated_answer': generated_answer,
            'generation': result['result'],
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
import sys
from io import StringIO
import io
import os
import json
import argparse
import re
import sys

from erdos import equal_function as erdos_equal_function
from real_erdos import equal_function as real_erdos_equal_function
from string_utils import strip_string
from math_utils import remove_boxed, last_boxed_only_string


def extract_answer(solution_str):
    answer_pattern = r"<answer>(.*?)</answer>"
    answer_content = re.search(answer_pattern, solution_str, re.DOTALL)
    answer_content = answer_content.group(1) if answer_content else None
    return answer_content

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
    

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluating acc")
    parser.add_argument('--dataset', type=str, default="GRASP")
    parser.add_argument('--model', type=str, default='Qwen2.5-3B-Instruct')
    parser.add_argument('--num_gpu', type=int, default=2)
    parser.add_argument('--seed', type=float, default=42)
    args = parser.parse_args()
    print(args)

    dataset_name = args.dataset
    model_name = args.model.split("/")[-1]
    result_dir = f"eval_results/{dataset_name}"
    result_path = os.path.join(result_dir, f"{model_name}.json")
    with open(result_path, 'r') as f:
        results = json.load(f)

    predictions = []
    corrects = []
    tool_call_number = 0
    subtasks = {}
    for result in results:
        pred = extract_answer(result["result"]) if "G1" not in args.model else extract_answer_soft(result["result"])
        if not pred:
            predictions.append(None)
            corrects.append(False)
        else:
            if result["dataset_name"].lower() == "erdos":
                correct = erdos_equal_function(pred, result["answer"], result)
            elif result["dataset_name"].lower() == "real_erdos":
                correct = real_erdos_equal_function(pred, result["answer"], result)
            else:
                correct = pred.strip().lower() == result["answer"].strip().lower()
            predictions.append(pred)
            corrects.append(correct)
        if "tool_results" in result and result["tool_results"]:
            tool_call_number += 1

        if result["dataset_name"] == "scene_graphs":
            task = "sgds" if "Determine which description best matches the Target Scene Graph." in result["prompt"] else "sgqa" 
            task_name = result["dataset_name"] + "_" + task
        else:
            task_name = result["dataset_name"]

        if task_name not in subtasks:
            subtasks[task_name] = {"correct": 0, "total": 1}
        else:
            subtasks[task_name]["total"] += 1

    assert len(predictions) == len(corrects) == len(results)
    dataset_size = len(predictions)
    eval_results = []
    for index in range(dataset_size):
        eval_result = {
            "index": index,
            "dataset_name": dataset_name,
            "prompt": results[index]["prompt"],
            "response": results[index]["result"],
            "pred": predictions[index],
            "answer": results[index]["answer"],
            "correct": corrects[index]
        }
        if "tool_results" in results[index]:
            eval_result["tool_results"] = results[index]["tool_results"]
            eval_result["assistant_outputs"] = results[index]["assistant_outputs"]

        eval_results.append(eval_result)

        task_name = results[index]["dataset_name"]
        if task_name == "scene_graphs":
            task = "sgds" if "Determine which description best matches the Target Scene Graph." in results[index]["prompt"] else "sgqa"
            task_name = task_name + "_" + task
        subtasks[task_name]["correct"] += corrects[index]
        
    print(f"Accurracy: {float(sum(corrects)) / dataset_size * 100:.2f}%")
    print(f"Tool call ratio: {float(tool_call_number) / dataset_size * 100:.2f}%")   
    print("Task performance:")
    for k, v in subtasks.items():
        print(f"{k}: {v['correct'] / v['total'] * 100:.2f}")

    save_path = os.path.join(result_dir, f"{model_name}_final.json")
    with open(save_path, 'w') as f:
        json.dump(eval_results, f, indent=2, ensure_ascii=False)
    print(f"Results saved to {save_path}")
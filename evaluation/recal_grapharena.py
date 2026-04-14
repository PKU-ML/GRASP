import os, json, argparse, re
from math_utils import remove_boxed, last_boxed_only_string
from string_utils import strip_string
import ast


from grapharena_tasks import *



QUERY_TEMPLATE = """
{instruction}

Approach the problem methodically. Ensure all conclusions are based on precise calculations and logical deductions. Feel free to explore various solution methods and cross-check results for consistency. Maintain dynamic thinking and always verify each step of your reasoning.

Present the final answer in <answer></answer> format, like this: <answer>ANSWER</answer>, where ANSWER is the final result or expression.

Think carefully and break down the problem step by step.
""".strip()


def convert_int_to_set(string):
    if string and string.isdigit():
        return f'[{string}]'
    return string


def extract_solution(solution_str, model_name):
    if 'graphwiz' in model_name.lower():
        last_index = solution_str.rfind("###")
        generated_answer = solution_str[last_index + 3:] if last_index != -1 else None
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


def clean(ans):
    if ans is None:
        ans = ''
    return ans.replace('text', '').replace('\\', '').replace('{', '').replace('}', '')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluating GraphArena")
    parser.add_argument('--model', type=str, default='Qwen3-4B-Thinking-2507')
    parser.add_argument('--dataset_name', type=str, default='GraphArena')
    args = parser.parse_args()

    result_path = os.path.join("eval_results", args.dataset_name)

    dataset_path = "datasets/GraphArena"
    with open(f'{dataset_path}/0shot.json', 'r') as f: ## Customize: modify to evaluate on few shot settings
        data_dict = json.load(f)
    problem_num = 100

    meta_data = {}
    full_result = {}
    less_is_better = ['GED', 'TSP', 'MVC', 'Distance'] 
    
    for task_name in ['Connected', 'Distance', 'Diameter', 'GED', 'MCP', 'MCS', 'MIS', 'MVC', 'Neighbor', 'TSP']:  ## Customize: choose what tasks to evaluate

        for difficulty in ['easy', 'hard']: ## Customize: choose what difficulties to evaluate

            tmp_result_path = os.path.join(result_path, f'{args.model.split("/")[-1]}')
            with open(tmp_result_path + f'/{task_name}_{difficulty}.json', 'r') as f:
                result = json.load(f)

            print(f'Evaluating task [{task_name}], difficulty [{difficulty}]')
            task = globals()[task_name + '_Task'](dataset_path)
            task.load_dataset(difficulty)
            prompts = [task.problem_set[i]["problem_text"] for i in range(0, problem_num)]
            
            final_result = []
            metrics = {'rank':[], 'feasible':[], 'MRR':[], 'hallu':[], 'acc': [],'top1':[], 'top3':[], 'len': []}
            for i in range(0, problem_num):
                response = result[i]['generation']
                if 'g1' in args.model.lower():
                    generated_answer = extract_answer_soft(response)
                else:
                    generated_answer = extract_solution(response, args.model)
                generated_answer = clean(generated_answer)
                
                gt = task.problem_set[i]['exact_answer']
                if gt is None:
                    try:
                        gt = task.problem_set[i]['approx_answer']
                    except:
                        gt = None
                
                if task_name in ["Distance", "Diameter"]:
                    generated_list = generated_answer.replace("[","").replace("]", "").split(',')
                    acc = len(generated_list) == gt + 1

                else:
                    if generated_answer is None:
                        generated_answer = ""

                    if '[' in prompts[i] and '[' not in generated_answer:
                        generated_answer = f'[{generated_answer}]'
                        
                    pred = task.check_solution(i, generated_answer)

                    metrics['feasible'].append(pred > 0)
                    metrics['hallu'].append(pred == -2)
                    if gt is not None:
                        if task_name in ['GED', 'TSP', 'MVC']:
                            acc = bool(0 <= pred and pred <= gt)
                        elif task_name in ['MCP', 'MCS', 'MIC']:
                            acc = bool(pred >= gt)
                        else:
                            acc = bool(pred == gt)
                    else:
                        acc = False

                metrics['acc'].append(acc)

                final_result.append({
                    'task': task_name,
                    'difficulty': difficulty,
                    'query': prompts[i],
                    'golden_answer': gt,
                    'generated_answer': generated_answer,
                    'generation': response,
                    'correct': acc
                })

            avg_feasible = sum(metrics['feasible']) / problem_num
            avg_hallu = sum(metrics['hallu']) / problem_num
            avg_acc = sum(metrics['acc']) / problem_num

            full_result[task_name + "_" + difficulty] = final_result
            meta_data[task_name + "_" + difficulty] = {
                'total': problem_num,
                'acc': avg_acc
            }


    avg_task_acc = 0
    for task in list(meta_data.keys()):
        avg_task_acc += meta_data[task]['acc']
    avg_task_acc /= len(list(meta_data.keys()))
    meta_data['average'] = avg_task_acc

    full_result['meta_data'] = meta_data
    print(full_result['meta_data'])
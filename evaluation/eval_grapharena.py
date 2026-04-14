import sys, os, json, argparse, re, ast, vllm, datasets
from collections import defaultdict
import numpy as np
from transformers import AutoTokenizer
import networkx as nx
import os

from grapharena_tasks import *
from tool_registry import ToolRegistry
from tool_parser import ToolCallParser
from llm_engine import VLLMWrapper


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


def load_llm(args):
    """加载LLM模型（使用VLLMWrapper）"""
    model_name = args.model.split('/')[-1]
    
    max_tokens = 16000
    
    llm = VLLMWrapper(
        model_path=args.model,
        max_tokens=max_tokens,
        tensor_parallel_size=args.num_gpu,
        gpu_memory_utilization=0.9,
        max_num_seqs=32,
    )
    
    return llm


def clean(ans):
    if ans is None:
        ans = ''
    return ans.replace('text', '').replace('\\', '').replace('{', '').replace('}', '')


def run_agent(
    initial_prompt: str,
    llm: VLLMWrapper,
    registry: ToolRegistry,
    parser: ToolCallParser,
    max_steps: int = 10
):
    """运行带工具调用的agent"""
    
    system_instruction = """You are a helpful AI assistant capable of using various tools.

    Core Principles:
    1. Never generate false or fabricated information.
    2. Use tools when external information is required.
    3. Provide direct answers when no tool is needed.

    Response Format Rules:

    【Situation 1: Need to think/reason before answering】
    <think>Your reasoning process here...</think>
    <answer>Final answer based on your reasoning...</answer>

    【Situation 2: Have enough information to answer directly】
    <answer>Direct answer here...</answer>

    【Situation 3: Need to use a tool】
    <think>Explain why you need to use a tool</think>
    <tool_call>{"name": "tool_name", "arguments": {"arg_name": "value"}}</tool_call>

    Tool calls MUST use this exact JSON format:
    {
        "name": "tool_name",
        "arguments": {
            "arg1": "value1",
            "arg2": "value2"
        }
    }

    Examples:
    {"name": "query_neighbor_information", "arguments": {"node_index": 1, "data_source": "cora", "k": 1}}
    {"name": "execute_code", "arguments": {"code_string": "x=3\ny=12\nresult=x+y\n"}}

    【Situation 4: After receiving tool response】
    <tool_response>The tool's response will appear here</tool_response>
    You now have two options:

        Option A: If you need more information from another tool
        <think>Explain why you need to use another tool</think>
        <tool_call>{"name": "next_tool_name", "arguments": {...}}</tool_call>

        Option B: If you have sufficient information
        <think>Analyze all gathered information</think>
        <answer>Final comprehensive answer</answer>

    Important Notes:
    - After a tool call, the system will return results within <tool_response> tags
    - You can think and make additional tool calls after receiving tool responses
    - Continue until you have sufficient information to provide a final answer
    - Always use the specified tag format
    - Keep responses clear and concise
    
    --- TOOL CONFIGURATION ---"""

    system_instruction += registry.get_system_prompt_snippet()
    
    messages = [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": initial_prompt}
    ]

    think_pattern = r"<think>(.*?)</think>"
    tool_call_pattern = r"<tool_call>(.*?)</tool_call>"
    answer_pattern = r"<answer>(.*?)</answer>"
    
    assistant_outputs = []
    tool_results = []
    for step in range(max_steps):
        assistant_output = llm.generate(messages)
        messages.append({"role": "assistant", "content": assistant_output})
        assistant_outputs.append(assistant_output)

        tool_call_content = re.search(tool_call_pattern, assistant_output, re.DOTALL)
        tool_call_content = tool_call_content.group(1) if tool_call_content else None
        if tool_call_content:
            success, tool_call = parser.parse(tool_call_content)
            if success:
                try:
                    tool_result = registry.call(tool_call)
                except Exception as e:
                    return assistant_outputs, tool_results, f"Tool Error - {e}"
                
                truncated_result = llm.truncate_tool_result(tool_result, messages)
                truncated_result = "<tool_response>" + truncated_result + "</tool_response>"
                tool_results.append(truncated_result)
        
                # Using specific 'tool' role if model supports it, otherwise 'user' acting as system
                messages.append({
                    "role": "tool", # vLLM specific models might map this to function role
                    "name": tool_call['name'],
                    "content": truncated_result
                })
        else:
            answer_content = re.search(answer_pattern, assistant_output, re.DOTALL)
            answer_content = answer_content.group(1) if answer_content else None
            if answer_content:
                return assistant_outputs, tool_results, assistant_output
            else:
                think_content = re.search(think_pattern, assistant_output, re.DOTALL)
                think_content = think_content.group(1) if think_content else None
                if not think_content:
                    return assistant_outputs, tool_results, assistant_output

    print("⚠️ Max steps reached.")
    return assistant_outputs, tool_results, messages[-1]['content']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluating GraphArena with tool calls")
    parser.add_argument('--model', type=str, default='models/Qwen3-4B-Thinking-2507')
    parser.add_argument('--num-gpu', type=int, default=1)
    parser.add_argument('--save-path', type=str, default='eval_results/GraphArena')
    parser.add_argument('--tokenizer', type=str, default=None)
    parser.add_argument('--max-length', type=int, default=16000)
    parser.add_argument('--config', type=str, default='toolconfig.json', help='Path to tool config')
    parser.add_argument('--max-steps', type=int, default=10, help='Maximum number of tool call steps')
    args = parser.parse_args()

    if args.tokenizer is None:
        args.tokenizer = args.model

    print(args)

    dataset_path = "datasets/GraphArena"
    with open(f'{dataset_path}/0shot.json', 'r') as f: ## Customize: modify to evaluate on few shot settings
        data_dict = json.load(f)
    problem_num = 100
    
    # 加载LLM
    LLM = load_llm(args)
    
    # 加载工具注册表和解析器
    registry = ToolRegistry(args.config)
    tool_parser = ToolCallParser(registry.schemas)

    meta_data = {}
    full_result = {}
    less_is_better = ['GED', 'TSP', 'MVC', 'Distance'] 
    
    for task_name in ['Connected', 'Distance', 'Diameter', 'GED', 'MCP', 'MCS', 'MIS', 'MVC', 'Neighbor', 'TSP']:  ## Customize: choose what tasks to evaluate
        for difficulty in ['easy', 'hard']: ## Customize: choose what difficulties to evaluate

            tmp_save_path = os.path.join(args.save_path, f'{args.model.split("/")[-1]}')
            os.makedirs(tmp_save_path, exist_ok=True)
            save_name = tmp_save_path + f'/{task_name}_{difficulty}.json'
            result = []
            if os.path.exists(save_name):
                with open(save_name, "r") as f:
                    result = json.load(f)
            existing_size = len(result)
            if existing_size == problem_num:
                print(f"{save_name} already exists, continue.")
                continue
            
            print(f'Evaluating task [{task_name}], difficulty [{difficulty}]')
            task = globals()[task_name + '_Task'](dataset_path)
            task.load_dataset(difficulty)
            prompts = [task.problem_set[i]["problem_text"] for i in range(0, problem_num)]

            metrics = {'rank':[], 'feasible':[], 'MRR':[], 'hallu':[], 'acc': [],'top1':[], 'top3':[], 'len': []}
            for i in range(0, problem_num):
                if i <= existing_size - 1:
                    continue
                # 构建查询提示
                instruction = "\nIf necessary, you can provide Python code as a string argument to the code execution tool.\n"
                query_prompt = prompts[i] + instruction
                
                # 运行agent
                assistant_outputs, tool_results, response = run_agent(
                    query_prompt, 
                    LLM, 
                    registry, 
                    tool_parser,
                    max_steps=args.max_steps
                )
                
                generated_answer = extract_solution(response, args.model)
                generated_answer = clean(generated_answer)
                
                gt = task.problem_set[i]['exact_answer']
                if gt is None:
                    try:
                        gt = task.problem_set[i]['approx_answer']
                    except:
                        gt = None
                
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

                result.append({
                    'task': task_name,
                    'difficulty': difficulty,
                    'query': prompts[i],
                    'golden_answer': gt,
                    'generated_answer': generated_answer,
                    'generation': response,
                    'assistant_outputs': assistant_outputs,
                    'tool_results': tool_results,
                    'correct': acc
                })
                
                print(f"✅ GraphArena: Sample {i + 1}/{problem_num} completed (Correct: {acc})")
            
                with open(tmp_save_path+f'/{task_name}_{difficulty}.json', 'w') as f:
                    json.dump(result, f, indent=4, ensure_ascii=False)

            avg_feasible = sum(metrics['feasible']) / problem_num
            avg_hallu = sum(metrics['hallu']) / problem_num
            avg_acc = sum(metrics['acc']) / problem_num

            full_result[task_name + "_" + difficulty] = result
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

    ## Save result
    os.makedirs(args.save_path, exist_ok=True)
    save_path = os.path.join(args.save_path, f'{args.model.split("/")[-1]}_eval_result.json')
    with open(save_path, 'w') as f:
        json.dump(full_result, f, indent=4, ensure_ascii=False)
    
    print(f"Results are saved to {save_path}")
    print(f"Average accuracy: {avg_task_acc * 100:.2f}%")

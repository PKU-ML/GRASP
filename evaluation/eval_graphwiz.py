from transformers import AutoTokenizer
import json
import os
import argparse
import re
import ast
import datasets
import networkx as nx

from tool_registry import ToolRegistry
from tool_parser import ToolCallParser
from llm_engine import VLLMWrapper
from collections import defaultdict


def extract_answer(solution_str, model_name):
    """提取答案"""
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


def load_llm(args):
    """加载LLM模型（使用VLLMWrapper）"""
    max_tokens = 16000
    
    llm = VLLMWrapper(
        model_path=args.model,
        max_tokens=max_tokens,
        tensor_parallel_size=args.num_gpu,
        gpu_memory_utilization=0.95,
        max_num_seqs=32,
    )
    
    return llm


def extract_last_num(text: str) -> float:
    """提取文本中的最后一个数字"""
    text = re.sub(r"(\d),(\d)", "\g<1>\g<2>", text)  # 处理形如 123,456
    res = re.findall(r"(\d+(\.\d+)?)", text)  # 匹配 123456.789
    if len(res) > 0:
        num_str = res[-1][0]
        return float(num_str)
    else:
        return 0.0


def construct_graph(s):
    """从字符串构建图"""
    edge_pattern = r'\((\d+)->(\d+)\)'
    edges = re.findall(edge_pattern, s)
    edges = [(int(u), int(v)) for u, v in edges]
    graph = nx.DiGraph()
    graph.add_edges_from(edges)
    return graph


def convert_int_to_set(string):
    """将单个整数转换为集合格式"""
    if string and type(string) == str and string.isdigit():
        return f'[{string}]'
    return string


def is_a_list_tuple(obj):
    """检查对象是否为列表或元组"""
    return obj and type(obj) in [list, tuple]


def is_valid_node_set(node_set):
    """验证节点集合是否有效"""
    if is_a_list_tuple(node_set):
        for ele in node_set:
            if type(ele) != int:
                return False
        return True
    return False


def is_valid_topological_sort(graph, node_set):
    """验证是否为有效的拓扑排序"""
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
    """验证答案的正确性"""
    golden_answer = truth.replace("###", "").strip()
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
    """根据任务类型返回答案格式说明"""
    if task in ['cycle', 'connectivity', 'hamilton', 'substructure', 'bipartite']:
        return "\nYour answer should be Yes or No."
    if task in ['flow', 'shortest', 'triangle']:
        return "\nYou need to format your answer as a float number."
    if task == 'topology':
        return "\nYou need to format your answer as a list of nodes, e.g., [node-1, node-2, ..., node-n]."
    raise ValueError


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


def evaluate_single_task(task, args, llm, registry, parser, results, existing_size, save_name):
    """评估单个任务"""
    dataset = datasets.load_dataset(f"datasets/GraphWiz-Revised", split=task)
    prompts = dataset['input_prompt']
    answers = dataset['answer']

    dataset_size = len(prompts)
    print(f"Test number for {task}: {dataset_size}")

    for index, prompt in enumerate(prompts):
        if index < existing_size:
            continue
            
        # 构建查询提示
        instruction = "\nIf necessary, you can provide Python code as a string argument to the code execution tool.\n"
        query_prompt = prompt + answer_format(task) + instruction
        
        # 运行agent
        assistant_outputs, tool_results, response = run_agent(
            query_prompt, 
            llm, 
            registry, 
            parser,
            max_steps=10
        )
        
        # 验证答案
        correct, generated_answer = verify_correctness_graphwiz(
            task=task,
            prompt=prompts[index],
            truth=answers[index],
            predict=response,
            model_name=args.model
        )
        
        results.append({
            'task': task,
            'query': prompts[index],
            'golden_answer': answers[index],
            'generated_answer': generated_answer,
            'generation': response,
            'assistant_outputs': assistant_outputs,
            'tool_results': tool_results,
            'correct': correct
        })
        print(f"✅ GraphWiz: Sample {index + 1}/{dataset_size} completed (Correct: {correct})")
        
        with open(save_name, 'w') as f:
            json.dump(results, f, indent=4, ensure_ascii=False)
    
    return results
    

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluating GraphWiz with tool calls")
    parser.add_argument('--model', type=str, default='models/Qwen3-4B-Thinking-2507')
    parser.add_argument('--num_gpu', type=int, default=1)
    parser.add_argument('--save_path', type=str, default='eval_results/Graphwiz')
    parser.add_argument('--config', type=str, default='toolconfig.json', help='Path to tool config')
    parser.add_argument('--seed', type=float, default=42)

    args = parser.parse_args()
    print(args)

    # 加载LLM
    llm = load_llm(args)
    
    # 加载工具注册表和解析器
    registry = ToolRegistry(args.config)
    tool_parser = ToolCallParser(registry.schemas)
    
    args.save_path = os.path.join(args.save_path, f'{args.model.split("/")[-1]}')
    os.makedirs(args.save_path, exist_ok=True)
    
    task_results = dict()
    for index, task in enumerate(['topology', 'cycle', 'connectivity', 'flow', 'bipartite', 'hamilton', 'shortest', 'substructure', 'triangle']):
        save_name = os.path.join(args.save_path, f"{task}_eval_result.json")
        results = []
        if os.path.exists(save_name):
            with open(save_name, "r") as f:
                results = json.load(f)
        existing_size = len(results)
    
        if existing_size == 400:
            print(f"Existing size is {existing_size}, ignore task {task}")
            continue
        
        print(f'Evaluating task [{task}] from index {existing_size}')
        results = evaluate_single_task(task, args, llm, registry, tool_parser, results, existing_size, save_name)
        
        task_results[task] = results
        print(f"Results are saved to {save_name}")

    correct_n, total_n = 0, 0
    task_acc = defaultdict(list)
    
    for task, results in task_results.items():
        for result in results:
            correct_n += result['correct']
            total_n += 1
            task_acc[task].append(result['correct'])
    
    acc = correct_n / total_n 
    for k, v in task_acc.items():
        task_acc[k] = sum(v) / len(v)
    
    print(f"Accuracy: {acc * 100:.2f}%")
    for k, v in task_acc.items():
        print(f"{k}: {v * 100:.2f}")


from transformers import AutoTokenizer
import json
import os
import argparse
import re
import ast
import datasets
import networkx as nx
from collections import deque, defaultdict

from tool_registry import ToolRegistry
from tool_parser import ToolCallParser
from llm_engine import VLLMWrapper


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


def load_llm(args):
    """加载LLM模型（使用VLLMWrapper）"""
    model_name = args.model.split('/')[-1]
    
    max_tokens = 16000
    
    llm = VLLMWrapper(
        model_path=args.model,
        max_tokens=max_tokens,
        tensor_parallel_size=args.num_gpu,
        seed=42,
        gpu_memory_utilization=0.95,
        max_num_seqs=32,
    )
    
    return llm


def extract_last_num(text: str) -> float:
    text = re.sub(r"(\d),(\d)", "\g<1>\g<2>", text)  # 处理形如 123,456
    res = re.findall(r"(\d+(\.\d+)?)", text)  # 匹配 123456.789
    if len(res) > 0:
        num_str = res[-1][0]
        return float(num_str)
    else:
        return 0.0


def construct_graph(nodes, edges, directed):
    G = nx.DiGraph() if directed else nx.Graph()
    
    # 如果 nodes 是字符串，先解析它
    if isinstance(nodes, str):
        nodes = json.loads(nodes) if nodes else []
    
    # 确保 nodes 是列表或可迭代对象
    if not isinstance(nodes, (list, tuple, set)):
        nodes = [nodes]
    
    # 确保所有节点都是整数类型（统一类型）
    nodes = [int(n) for n in nodes]
    G.add_nodes_from(nodes)

    # 如果 edges 是字符串，先解析它
    if isinstance(edges, str):
        edges = json.loads(edges) if edges else []
    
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


def is_valid_shortest_path(graph, node_sequence, start_node, end_node):
    """验证最短路径"""
    if len(node_sequence) < 2:
        return False
    
    # 检查起始和结束节点
    if start_node is not None and node_sequence[0] != int(start_node):
        return False
    if end_node is not None and node_sequence[-1] != int(end_node):
        return False
    
    # 检查路径是否有效（边是否存在）
    for i in range(len(node_sequence) - 1):
        u, v = int(node_sequence[i]), int(node_sequence[i + 1])
        if not graph.has_edge(u, v):
            return False
    
    # 检查是否真的是最短路径（使用networkx验证）
    try:
        actual_shortest = nx.shortest_path(graph, source=int(start_node), target=int(end_node))
        # 如果找到了最短路径，检查长度是否匹配
        if len(actual_shortest) == len(node_sequence):
            return True
        return False
    except nx.NetworkXNoPath:
        # 如果没有路径，检查给定的路径是否有效
        return False


def verify_correctness_nlgraph(task, truth, predict, model_name, nodes, edges, directed, start_node, end_node):
    """验证NLGraph任务的答案正确性"""
    
    # 解析truth（可能是JSON字符串）
    try:
        if isinstance(truth, str):
            golden_answer = json.loads(truth) if truth.startswith('[') or truth.startswith('{') else truth.strip()
        else:
            golden_answer = truth
    except:
        golden_answer = truth.strip() if isinstance(truth, str) else truth
    
    generated_answer = extract_answer(predict, model_name)
    
    if not generated_answer or golden_answer is None:
        correct = False
        return correct, generated_answer

    # Yes or No 类型
    if task in ["connectivity", "cycle"]:
        golden_str = str(golden_answer).lower() if not isinstance(golden_answer, str) else golden_answer.lower()
        generated_str = str(generated_answer).lower() if generated_answer else ""
        correct = golden_str == generated_str
        return correct, generated_answer

    # Integer number 类型
    if task == "flow":
        try:
            if isinstance(golden_answer, (int, float)):
                golden_num = float(golden_answer)
            else:
                golden_num = extract_last_num(str(golden_answer))
            
            generated_num = extract_last_num(str(generated_answer))
            correct = abs(golden_num - generated_num) < 1e-2
        except Exception as e:
            correct = False
            print(f"Number conversion errors {e}: {generated_answer}, {golden_answer}")
        return correct, generated_answer

    # List of nodes 类型
    if task in ["hamilton", "shortest_path", "topology"]:
        try:
            if isinstance(golden_answer, str):
                golden_list = json.loads(golden_answer)
            else:
                golden_list = list(golden_answer)
            
            if isinstance(generated_answer, str):
                generated_list = json.loads(convert_int_to_set(generated_answer))
            else:
                generated_list = list(generated_answer) if generated_answer else []
            
            # 对于 topology 和 hamilton，需要构建图来验证
            if task == "topology":
                if nodes and edges:
                    graph = construct_graph(nodes, edges, directed)
                    correct = is_valid_topological_sort(graph, generated_list)
                else:
                    # 如果没有图信息，只检查格式
                    correct = is_valid_node_set(generated_list)
            elif task == "hamilton":
                if nodes and edges:
                    graph = construct_graph(nodes, edges, directed)
                    correct = is_valid_hamiltonian_path(graph, generated_list)
                else:
                    correct = is_valid_node_set(generated_list)
            elif task == "shortest_path":
                if nodes and edges and start_node is not None and end_node is not None:
                    graph = construct_graph(nodes, edges, directed)
                    correct = is_valid_shortest_path(graph, generated_list, start_node, end_node)
                else:
                    correct = is_valid_node_set(generated_list)
            else:
                correct = False
                
        except Exception as e:
            correct = False
            print(f"List conversion errors {e}: {generated_answer}, {golden_answer}")
        return correct, generated_answer

    # List of edges 类型
    if task == "matching":
        try:
            if isinstance(golden_answer, str):
                golden_list = json.loads(golden_answer)
            else:
                golden_list = list(golden_answer)
            
            golden_list = sorted([sorted(sublist) if isinstance(sublist, list) else [sublist] for sublist in golden_list])
            
            if isinstance(generated_answer, str):
                generated_list = json.loads(convert_int_to_set(generated_answer))
            else:
                generated_list = list(generated_answer) if generated_answer else []
            
            generated_list = sorted([sorted(sublist) if isinstance(sublist, list) else [sublist] for sublist in generated_list])
            correct = (golden_list == generated_list)
        except Exception as e:
            correct = False
            print(f"List conversion errors {e}: {generated_answer}, {golden_answer}")
        return correct, generated_answer

    # Two-dimensional list (GNN embeddings)
    if task == "gnn":
        try:
            if isinstance(golden_answer, str):
                golden_list = json.loads(golden_answer)
            else:
                golden_list = list(golden_answer)
            
            if isinstance(generated_answer, str):
                generated_list = json.loads(generated_answer)
            else:
                generated_list = list(generated_answer) if generated_answer else []
            
            # 检查维度是否匹配
            if len(golden_list) != len(generated_list):
                correct = False
            else:
                # 对于嵌入向量，允许一定的数值误差
                correct = True
                for g, gen in zip(golden_list, generated_list):
                    if len(g) != len(gen):
                        correct = False
                        break
                    for g_val, gen_val in zip(g, gen):
                        if abs(float(g_val) - float(gen_val)) > 1e-2:
                            correct = False
                            break
                    if not correct:
                        break
        except Exception as e:
            correct = False
            print(f"GNN conversion errors {e}: {generated_answer}, {golden_answer}")
        return correct, generated_answer
    
    raise NotImplementedError(f"Task {task} not implemented")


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


def evaluate(args, llm, registry, parser):
    dataset = datasets.load_dataset(f"datasets/NLGraph", split="test")
    questions = dataset['prompt']
    answers = dataset['answer']
    tasks = dataset['task']

    dataset_size = len(questions)
    print(f"Test number: {dataset_size}")

    results = []
    for index in range(dataset_size):
        # 构建查询提示
        instruction = "\nIf necessary, you can provide Python code as a string argument to the code execution tool.\n"
        query_prompt = questions[index] + instruction
        
        # 运行agent
        assistant_outputs, tool_results, response = run_agent(
            query_prompt, 
            llm, 
            registry, 
            parser,
            max_steps=10
        )
        
        # 解析数据集中的图信息
        nodes = dataset["nodes"][index] if "nodes" in dataset.column_names else None
        edges = dataset["edges"][index] if "edges" in dataset.column_names else None
        direction_str = dataset["direction"][index] if "direction" in dataset.column_names else None
        directed = True if direction_str == "directed" else False
        start_node = dataset["start_node"][index] if "start_node" in dataset.column_names else None
        end_node = dataset["end_node"][index] if "end_node" in dataset.column_names else None
        
        # 验证答案
        correct, generated_answer = verify_correctness_nlgraph(
            task=tasks[index],
            truth=answers[index],
            predict=response,
            model_name=args.model,
            nodes=nodes,
            edges=edges,
            directed=directed,
            start_node=start_node,
            end_node=end_node
        )
        
        results.append({
            'task': tasks[index],
            'query': questions[index],
            'golden_answer': answers[index],
            'generated_answer': generated_answer,
            'generation': response,
            'assistant_outputs': assistant_outputs,
            'tool_results': tool_results,
            'correct': correct
        })
        
        print(f"✅ NLGraph: Sample {index + 1}/{dataset_size} completed (Correct: {correct})")
    
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluating NLGraph with tool calls")
    parser.add_argument('--model', type=str, default='models/Qwen3-4B-Thinking-2507')
    parser.add_argument('--num_gpu', type=int, default=8)
    parser.add_argument('--save_path', type=str, default='eval_results/NLGraph')
    parser.add_argument('--config', type=str, default='toolconfig.json', help='Path to tool config')
    parser.add_argument('--seed', type=float, default=42)

    args = parser.parse_args()
    print(args)

    # 加载LLM
    llm = load_llm(args)
    
    # 加载工具注册表和解析器
    registry = ToolRegistry(args.config)
    tool_parser = ToolCallParser(registry.schemas)
    
    results = evaluate(args, llm, registry, tool_parser)

    ## Save result
    os.makedirs(args.save_path, exist_ok=True)
    save_path = os.path.join(args.save_path, f'{args.model.split("/")[-1]}_eval_result.json')
    with open(save_path, 'w') as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    correct_n = 0
    task_result = defaultdict(list)
    for result in results:
        correct_n += result['correct']
        task_result[result['task']].append(result['correct'])
    acc = correct_n / len(results)
    for k, v in task_result.items():
        task_result[k] = sum(v) / len(v)
    
    print(f"Accuracy: {acc * 100:.2f}%")
    for k, v in task_result.items():
        print(f"{k}: {v * 100:.2f}")


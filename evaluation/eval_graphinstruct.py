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


def is_maximal_scc(graph, node_set):   
    node_set = set(node_set) if not isinstance(node_set, set) else node_set
    
    if len(node_set) == 0:
        return False
    
    # 1. 检查节点是否都在图中
    if not node_set.issubset(set(graph.nodes())):
        missing_nodes = node_set - set(graph.nodes())
        print(f"以下节点不在图中: {missing_nodes}")
        return False
    
    # 2. 检查是否是一个强连通分量
    # 对于有向图，使用强连通分量；对于无向图，使用连通分量
    if isinstance(graph, nx.DiGraph):
        # 有向图：检查强连通
        subgraph = graph.subgraph(node_set)
        if not nx.is_strongly_connected(subgraph):
            print("该节点集合不是强连通的")
            return False
    else:
        # 无向图：检查连通
        subgraph = graph.subgraph(node_set)
        if not nx.is_connected(subgraph):
            print("该节点集合不是连通的")
            return False
    
    # 3. 获取图中所有的强连通分量（或连通分量）
    if isinstance(graph, nx.DiGraph):
        all_sccs = list(nx.strongly_connected_components(graph))
    else:
        all_sccs = list(nx.connected_components(graph))
    
    # 4. 找到最大SCC的size
    if not all_sccs:
        # 如果图没有SCC（空图），则只有空集合是有效的
        return len(node_set) == 0
    
    max_size = max(len(scc) for scc in all_sccs)
    
    # 5. 检查当前节点集合的size是否等于最大size
    if len(node_set) != max_size:
        print(f"不是最大的：最大SCC大小为{max_size}，当前大小为{len(node_set)}")
        return False
    
    # 6. 验证当前节点集合确实是某个最大SCC
    # 检查是否存在一个最大SCC与当前集合相等
    largest_sccs = [scc for scc in all_sccs if len(scc) == max_size]
    for scc in largest_sccs:
        if scc == node_set:
            return True
    
    # 如果当前集合大小等于最大size但不是任何一个最大SCC，说明有问题
    print("该集合大小等于最大SCC大小，但不是任何一个有效的最大SCC")
    return False


def is_eulerian_path(graph, node_sequence):
    if len(node_sequence) < 2:
        print("路径至少需要2个节点")
        return False
    
    for node in node_sequence:
        if node not in graph.nodes():
            print(f"节点 {node} 不在图中")
            return False
    
    # 2. 边数检查：欧拉路径的边数 = 节点数 - 1
    expected_edges = len(node_sequence) - 1
    actual_edges = graph.number_of_edges()
    if expected_edges > actual_edges:
        print(f"路径需要 {expected_edges} 条边，但图只有 {actual_edges} 条边")
        return False
    
    # 3. 检查路径是否有效（边是否存在）
    visited_edges = set()
    for i in range(len(node_sequence) - 1):
        u, v = node_sequence[i], node_sequence[i + 1]
        
        if not graph.has_edge(u, v):
            print(f"边 ({u}, {v}) 不存在于图中")
            return False
        
        if isinstance(graph, nx.Graph) and not isinstance(graph, nx.DiGraph):
            edge_key = tuple(sorted((u, v)))
        else:
            edge_key = (u, v)
        
        if edge_key in visited_edges:
            print(f"边 ({u}, {v}) 被重复访问")
            return False
        
        visited_edges.add(edge_key)
    
    # 4. 检查是否访问了所有边
    if len(visited_edges) != actual_edges:
        print(f"只访问了 {len(visited_edges)}/{actual_edges} 条边，不是所有边都被访问")
        return False
    return True



def is_valid_bfs_sequence(graph, node_sequence, start_node):  
    start_node = int(start_node)  
    if len(node_sequence) == 0:
        return False
    
    for node in node_sequence:
        if node not in graph.nodes():
            print(f"节点 {node} 不在图中")
            return False
    
    # 2. 检查起始节点
    if start_node is not None:
        if node_sequence[0] != start_node:
            print(f"序列起始节点应为 {start_node}，但实际是 {node_sequence[0]}")
            return False
    
    # 3. 计算从起始节点可达的所有节点（使用BFS）
    start = node_sequence[0]
    reachable_nodes = {start}
    distances = {start: 0}
    queue = deque([start])
    
    while queue:
        current = queue.popleft()
        for neighbor in graph.neighbors(current):
            if neighbor not in distances:
                distances[neighbor] = distances[current] + 1
                reachable_nodes.add(neighbor)
                queue.append(neighbor)
    
    # 4. 检查序列是否包含所有可达节点
    sequence_set = set(node_sequence)
    
    if sequence_set != reachable_nodes:
        missing = reachable_nodes - sequence_set
        extra = sequence_set - reachable_nodes
        if missing:
            print(f"序列缺少可达节点: {missing}")
            return False
        if extra:
            print(f"序列包含不可达节点: {extra}")
            return False
    
    # 5. 验证序列：按层验证，同一层的节点必须连续出现
    # 但同一层内的顺序可以任意
    seq_index = 0
    current_level = 0
    
    while seq_index < len(node_sequence):
        # 收集当前层的所有节点
        current_level_nodes = []
        level_start_index = seq_index
        
        # 找到当前层的所有节点
        while seq_index < len(node_sequence):
            node = node_sequence[seq_index]
            if distances[node] == current_level:
                current_level_nodes.append(node)
                seq_index += 1
            else:
                break
        
        # 验证当前层的节点集合是否正确
        expected_level_nodes = {n for n in reachable_nodes if distances[n] == current_level}
        actual_level_nodes = set(current_level_nodes)
        
        if actual_level_nodes != expected_level_nodes:
            missing = expected_level_nodes - actual_level_nodes
            extra = actual_level_nodes - expected_level_nodes
            if missing:
                print(f"第 {current_level} 层缺少节点: {missing}")
                return False
            if extra:
                print(f"第 {current_level} 层包含不应在此层的节点: {extra}")
                return False
        
        current_level += 1
    
    return True



def is_valid_dfs_sequence(graph, node_sequence, start_node):
    start_node = int(start_node)
    if len(node_sequence) == 0:
        print("节点序列不能为空")
        return False
    
    for node in node_sequence:
        if node not in graph.nodes():
            print(f"节点 {node} 不在图中")
            return False
    
    # 2. 检查起始节点
    if start_node is not None:
        if node_sequence[0] != start_node:
            print(f"序列起始节点应为 {start_node}，但实际是 {node_sequence[0]}")
            return False
    
    # 3. 计算从起始节点可达的所有节点（使用BFS）
    start = node_sequence[0]
    reachable_nodes = {start}
    queue_bfs = deque([start])
    
    while queue_bfs:
        current = queue_bfs.popleft()
        for neighbor in graph.neighbors(current):
            if neighbor not in reachable_nodes:
                reachable_nodes.add(neighbor)
                queue_bfs.append(neighbor)
    
    # 4. 检查序列是否包含所有可达节点
    sequence_set = set(node_sequence)
    
    if sequence_set != reachable_nodes:
        missing = reachable_nodes - sequence_set
        extra = sequence_set - reachable_nodes
        
        if missing:
            print(f"序列缺少可达节点: {missing}")
            return False
        if extra:
            print(f"序列包含不可达节点: {extra}")
            return False
    
    # 5. 模拟DFS验证：使用栈模拟DFS遍历
    visited = set()
    stack = [start]
    visited.add(start)
    seq_index = 1  # 起始节点已经在位置0
    
    while stack and seq_index < len(node_sequence):
        current = stack[-1]
        next_node = node_sequence[seq_index]
        
        # 获取当前节点的未访问邻居
        unvisited_neighbors = [n for n in graph.neighbors(current) if n not in visited]
        
        if next_node in unvisited_neighbors:
            # 序列中的下一个节点是当前节点的未访问邻居，继续深入
            visited.add(next_node)
            stack.append(next_node)
            seq_index += 1
        else:
            # 序列中的下一个节点不是当前节点的邻居，需要回溯
            # 检查是否可以回溯到栈中的某个节点
            found = False
            for i in range(len(stack) - 1, -1, -1):
                ancestor = stack[i]
                if next_node in graph.neighbors(ancestor) and next_node not in visited:
                    # 回溯到ancestor，然后访问next_node
                    stack = stack[:i+1]
                    visited.add(next_node)
                    stack.append(next_node)
                    seq_index += 1
                    found = True
                    break
            
            if not found:
                # 无法找到有效的回溯路径
                print(f"在位置 {seq_index}，节点 {next_node} 无法从当前DFS路径到达")
                print(f"当前栈: {stack}, 当前节点: {current}, 未访问邻居: {unvisited_neighbors}")
                return False
    
    # 验证是否所有节点都被访问
    if seq_index != len(node_sequence):
        print(f"序列验证未完成，已处理 {seq_index} 个节点，但序列有 {len(node_sequence)} 个节点")
        return False
    
    return True


def verify_correctness_graphinstruct(task, truth, predict, model_name, nodes, edges, directed, start_node):    
    golden_answer = truth.replace("###", "").strip()
    generated_answer = extract_answer(predict, model_name)
    
    if not generated_answer or not golden_answer:
        correct = False
        return correct, generated_answer

    # Yes or No
    if task in ["connectivity", "cycle", "edge"]:
        correct = golden_answer.lower() == generated_answer.lower()
        return correct, generated_answer

    # Float number
    if task in ["clustering_coefficient", "jaccard"]:
        golden_answer = extract_last_num(golden_answer)
        generated_answer = extract_last_num(generated_answer)
        correct = True if abs(golden_answer- generated_answer) < 1e-2 else False
        return correct, generated_answer

    # Integer number
    if task in ["mst", "common_neighbor", "degree", "diameter", "maximum_flow", "page_rank", "shortest_path"]:
        try:
            generated_answer = int(generated_answer)
        except Exception as e:
            correct = False
            print(f"Integer conversion errors {e}: {generated_answer}, {golden_answer}")
            return correct, generated_answer
        correct = (generated_answer == int(golden_answer))
        return correct, generated_answer

    # Unordered edge set
    if task in ["bipartite"]:
        golden_list = list(ast.literal_eval(golden_answer))
        golden_list = sorted([sorted(sublist) for sublist in golden_list])

        try:
            generated_list = list(ast.literal_eval(convert_int_to_set(generated_answer)))
        except Exception as e:
            correct = False
            print(f"List conversion errors {e}: {generated_answer}, {golden_answer}")
            return correct, generated_answer
        
        generated_list = sorted([sorted(sublist) for sublist in generated_list])
        correct = (golden_list == generated_list)
        return correct, generated_answer

    # Unordered node set
    if task in ["neighbor", "predecessor"]:
        golden_list = list(ast.literal_eval(golden_answer))
        golden_list = sorted(golden_list)
        try:
            generated_list = list(ast.literal_eval(convert_int_to_set(generated_answer)))
        except Exception as e:
            correct = False
            print(f"List conversion errors {e}: {generated_answer}, {golden_answer}")
            return correct, generated_answer
        generated_list = sorted(generated_list)
        correct = (golden_list == generated_list)
        return correct, generated_answer

    
    # Not unique answer
    if task in ["bfs", "dfs", "connected_component", "euler_path", "hamiltonian_path",  "topological_sort"]:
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
            if task == "connected_component":
                correct = is_maximal_scc(graph, generated_list)
                return correct, generated_answer
            
            if task == "euler_path":
                correct = is_eulerian_path(graph, generated_list)
                return correct, generated_answer

            if task == "topological_sort":
                correct = is_valid_topological_sort(graph, generated_list)
                return correct, generated_answer
            
            if task == "hamiltonian_path":
                correct = is_valid_hamiltonian_path(graph, generated_list)
                return correct, generated_answer

            if task == "bfs":
                correct = is_valid_bfs_sequence(graph, generated_list, start_node)
                return correct, generated_answer
            
            if task == "dfs":
                correct = is_valid_dfs_sequence(graph, generated_list, start_node)
                return correct, generated_answer
        except Exception as e:
            correct = False
            print(f"Verifier errors {e}: {generated_answer}, {golden_answer}")
            return correct, generated_answer
        
        raise NotImplementedError

    raise NotImplementedError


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
    dataset = datasets.load_dataset(f"/mnt/dolphinfs/ssd_pool/docker/user/hadoop-ai-search/guoxiaojun07/datasets/GraphInstruct", split="test")
    prompts = dataset['prompt']
    answers = dataset['answer']
    tasks = dataset['task']

    dataset_size = len(prompts)
    print(f"Test number: {dataset_size}")

    results = []
    for index in range(dataset_size):
        # 构建查询提示
        instruction = "\nIf necessary, you can provide Python code as a string argument to the code execution tool.\n"
        query_prompt = prompts[index] + instruction
        
        # 运行agent
        assistant_outputs, tool_results, response = run_agent(
            query_prompt, 
            llm, 
            registry, 
            parser,
            max_steps=10
        )
        
        # 验证答案
        correct, generated_answer = verify_correctness_graphinstruct(
            task=tasks[index],
            truth=answers[index],
            predict=response,
            model_name=args.model,
            nodes=dataset["nodes"][index],
            edges=dataset["graph"][index],
            directed=bool(dataset["directed"][index]),
            start_node=dataset["start_node"][index]
        )
        
        results.append({
            'task': tasks[index],
            'query': prompts[index],
            'golden_answer': answers[index],
            'generated_answer': generated_answer,
            'generation': response,
            'assistant_outputs': assistant_outputs,
            'tool_results': tool_results,
            'correct': correct
        })
        
        print(f"✅ GraphInstruct: Sample {index + 1}/{dataset_size} completed (Correct: {correct})")
    
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluating GraphInstruct with tool calls")
    parser.add_argument('--model', type=str, default='/mnt/dolphinfs/ssd_pool/docker/user/hadoop-ai-search/guoxiaojun07/models/Qwen3-4B-Thinking-2507')
    parser.add_argument('--num_gpu', type=int, default=8)
    parser.add_argument('--save_path', type=str, default='/mnt/dolphinfs/ssd_pool/docker/user/hadoop-ai-search/guoxiaojun07/eval_results/GraphInstruct')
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


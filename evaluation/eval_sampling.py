import argparse
import sys
import json
import os
import re
import ast
import random
import networkx as nx

from datasets import load_dataset
from torch_geometric.datasets import OGB_MAG

from tool_registry import ToolRegistry
from tool_parser import ToolCallParser
from llm_engine import VLLMWrapper

def run_agent(
    initial_prompt: str,
    llm: VLLMWrapper,
    registry: ToolRegistry,
    parser: ToolCallParser,
    max_steps: int = 1000
):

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
    
    # 将“最初的任务描述”也写进 system message，这样在长对话 / 多轮工具调用时，
    # 即使中间的 user/assistant 历史被裁剪，模型也不会忘记最初的问题。
    system_instruction += f"""

    --- ORIGINAL TASK DESCRIPTION ---
    Below is the user's original request that you must ALWAYS keep in mind,
    even after many tool calls and long reasoning steps.

    <original_task>
    {initial_prompt}
    </original_task>

    - Every tool call, thought step, and final answer MUST be directly aimed at solving this task.
    - When you are unsure what to do next, RE-READ this original_task block and continue from there.
    """
    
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
                # print("Tool Response: ", truncated_result)
        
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


def extract_answer(solution_str, model_name):
    """从模型输出中提取答案"""
    answer_pattern = r"<answer>(.*?)</answer>"
    generated_answer = re.search(answer_pattern, solution_str, re.DOTALL)
    generated_answer = generated_answer.group(1) if generated_answer else None

    if generated_answer is None:
        pattern = r"(?:the (?:final )?answer is\s*)(.*)"
        match = re.search(pattern, solution_str, re.IGNORECASE)
        if match:
            generated_answer = match.group(1).strip()
        else:
            generated_answer = None
    return generated_answer


def load_ogbn_mag_graph(mag_dir="datasets"):
    """加载ogbn-mag图并转换为networkx图"""
    dataset = OGB_MAG(root=mag_dir)
    hetero_data = dataset[0]  # HeteroData object
    
    # ogbn-mag是有向图
    graph = nx.DiGraph()

    # 收集所有节点（从所有节点类型）
    all_nodes = set()
    for node_type in hetero_data.node_types:
        num_nodes = hetero_data[node_type].num_nodes
        node_offset = len(all_nodes)
        nodes = list(range(node_offset, node_offset + num_nodes))
        all_nodes.update(nodes)

    graph.add_nodes_from(all_nodes)

    # 收集所有边（从所有边类型）
    node_type_offsets = {}
    current_offset = 0
    for node_type in hetero_data.node_types:
        node_type_offsets[node_type] = current_offset
        current_offset += hetero_data[node_type].num_nodes

    # 遍历所有边类型并添加边
    for edge_type in hetero_data.edge_types:
        src_type, relation, dst_type = edge_type
        edge_index = hetero_data[edge_type].edge_index
        if edge_index is not None and edge_index.numel() > 0:
            src_offset = node_type_offsets[src_type]
            dst_offset = node_type_offsets[dst_type]
            edge_index_np = edge_index.cpu().numpy()
            edges = [(int(src_offset + edge_index_np[0, i]), int(dst_offset + edge_index_np[1, i])) 
                    for i in range(edge_index_np.shape[1])]
            graph.add_edges_from(edges)
    
    return graph


def verify_correctness_sampling(
    predict,
    start_node,
    model_name,
    min_nodes=200,
    max_nodes=500,
    mag_dir=None,
    output_dir=None,
    original_graph=None,
):
    """
    验证子图采样任务的正确性
    
    Args:
        predict: 模型输出的完整回答
        start_node: 起始节点索引
        model_name: 模型名称
        min_nodes: 最小节点数（默认200）
        max_nodes: 最大节点数（默认500）
        mag_dir: ogbn-mag数据集目录（当 original_graph 未提供时才会使用）
        output_dir: 输出文件目录（用于读取边列表文件）
        original_graph: 预先加载好的原始图（networkx 图）。如果提供将复用该图，避免重复加载。
    
    Returns:
        correct: 是否正确
        generated_answer: 提取出的边列表（字符串或列表）
        details: 验证详细信息
    """
    # 提取答案
    generated_answer = extract_answer(predict, model_name)
    
    # 首先尝试从文件中读取边列表（如果模型将结果写入了文件）
    edge_list = None
    file_path = None
    
    # 如果答案看起来是文件路径，直接尝试读取
    if generated_answer and os.path.exists(generated_answer.strip()):
        file_path = generated_answer.strip()
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read().strip()
                # 兼容三种格式：
                # 1) JSON / Python list: [[u,v], ...]
                # 2) jsonl: each line is [u,v]
                if "\n" in content and (file_path.endswith(".jsonl") or (content.lstrip().startswith("[") and not content.strip().startswith("[["))):
                    # 尝试 jsonl（逐行解析，每行一个 JSON 数组）
                    lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
                    if len(lines) > 0:
                        edge_list = [json.loads(ln) for ln in lines]
                    else:
                        edge_list = []
                else:
                    try:
                        edge_list = json.loads(content)
                    except json.JSONDecodeError:
                        edge_list = ast.literal_eval(content)
            print(f"✅ 从答案指定的文件读取边列表: {file_path} ({len(edge_list)}条边)")
        except Exception as e:
            print(f"⚠️ 读取答案指定的文件失败 {file_path}: {e}")
            file_path = None
    
    # 如果还没找到，尝试从 output_dir 中查找文件
    if edge_list is None and output_dir:
        # 尝试查找可能的文件名模式
        possible_filenames = [
            f"sampled_graph_{start_node}_{min_nodes}_{max_nodes}.txt",
            f"sampled_graph_{start_node}_{min_nodes}_{max_nodes}.json",
            f"sampled_graph_{start_node}_{min_nodes}_{max_nodes}.jsonl",
        ]
        
        for filename in possible_filenames:
            file_path = os.path.join(output_dir, filename)
            if os.path.exists(file_path):
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read().strip()
                        # 兼容三种格式：
                        # 1) JSON / Python list: [[u,v], ...]
                        # 2) jsonl: each line is [u,v]
                        if "\n" in content and (file_path.endswith(".jsonl") or (content.lstrip().startswith("[") and not content.strip().startswith("[["))):
                            # 尝试 jsonl（逐行解析，每行一个 JSON 数组）
                            lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
                            if len(lines) > 0:
                                edge_list = [json.loads(ln) for ln in lines]
                            else:
                                edge_list = []
                        else:
                            try:
                                edge_list = json.loads(content)
                            except json.JSONDecodeError:
                                edge_list = ast.literal_eval(content)
                    print(f"✅ 从文件读取边列表: {file_path} ({len(edge_list)}条边)")
                    break
                except Exception as e:
                    print(f"⚠️ 读取文件失败 {file_path}: {e}")
                    continue
    
    # 如果文件读取失败，尝试从答案中解析
    if edge_list is None:
        if not generated_answer:
            return False, None, {"error": "无法提取答案，且未找到边列表文件"}
        
        # 尝试解析边列表
        try:
            # 尝试从字符串中提取JSON格式的列表
            if isinstance(generated_answer, str):
                # 移除可能的代码块标记
                generated_answer = generated_answer.strip()
                # 尝试直接解析
                if generated_answer.startswith('[') and generated_answer.endswith(']'):
                    edge_list = ast.literal_eval(generated_answer)
                else:
                    # 尝试从文本中提取列表
                    match = re.search(r'\[\[.*?\]\]', generated_answer, re.DOTALL)
                    if match:
                        edge_list = ast.literal_eval(match.group(0))
                    else:
                        return False, generated_answer, {"error": "无法解析边列表格式"}
            else:
                edge_list = generated_answer
        except Exception as e:
            return False, generated_answer, {"error": f"解析边列表时出错: {e}"}
        
    # 验证边列表格式
    try:
        if not isinstance(edge_list, list):
            return False, generated_answer, {"error": "答案不是列表格式"}
        
        print(f"共采样{len(edge_list)}条边")
        
        # 验证每个元素是否为二元组/列表
        valid_edges = []
        for edge in edge_list:
            if not isinstance(edge, (list, tuple)) or len(edge) != 2:
                continue
            try:
                u, v = int(edge[0]), int(edge[1])
                valid_edges.append((u, v))
            except (ValueError, TypeError):
                continue
        
        if len(valid_edges) == 0:
            return False, generated_answer, {"error": "没有有效的边"}
        
        # 收集所有节点
        sampled_nodes = set()
        for u, v in valid_edges:
            sampled_nodes.add(u)
            sampled_nodes.add(v)
        
        node_count = len(sampled_nodes)
        
        # 验证节点数量
        if node_count < min_nodes or node_count > max_nodes:
            return False, generated_answer, {
                "error": f"节点数量不符合要求: {node_count} (要求: {min_nodes}-{max_nodes})",
                "node_count": node_count
            }
        
        # 加载原图进行验证（如果未传入预加载好的图，则在此处加载一次）
        if original_graph is None:
            if mag_dir is None:
                mag_dir = "datasets"
            try:
                original_graph = load_ogbn_mag_graph(mag_dir)
            except Exception as e:
                return False, generated_answer, {"error": f"无法加载原图: {e}"}
        
        # 验证所有边都在原图中
        invalid_edges = []
        for u, v in valid_edges:
            if (not original_graph.has_edge(u, v) and not original_graph.has_edge(v, u)):
                invalid_edges.append((u, v))
        
        if len(invalid_edges) > 0:
            return False, generated_answer, {
                "error": f"发现无效边: {len(invalid_edges)}条边不在原图中",
                "invalid_edges": invalid_edges[:10]  # 只显示前10条
            }
        
        # 验证起始节点是否在子图中
        # 允许子图包含多个连通分量（从不同节点开始游走的情况）
        # 构建采样出的子图（无向图，用于连通性检查）
        subgraph = nx.Graph()
        subgraph.add_edges_from(valid_edges)
        
        # 检查起始节点是否在子图中（基本要求）
        if start_node not in sampled_nodes:
            return False, generated_answer, {
                "error": f"起始节点 {start_node} 不在采样子图中",
                "node_count": node_count
            }
        
        # 检查连通分量信息（用于调试和报告）
        is_connected = nx.is_connected(subgraph)
        connected_components = list(nx.connected_components(subgraph))
        num_components = len(connected_components)
        
        # 找到起始节点所在的连通分量
        start_component = None
        for comp in connected_components:
            if start_node in comp:
                start_component = comp
                break
        
        start_component_size = len(start_component) if start_component else 0
        
        # 验证通过：只要起始节点在子图中，总节点数符合要求，所有边有效即可
        # 不要求整个子图连通，允许从多个节点开始游走
        result_details = {
            "node_count": node_count,
            "edge_count": len(valid_edges),
            "is_connected": is_connected,
            "num_components": num_components,
            "start_component_size": start_component_size
        }
        if file_path:
            result_details["edge_list_file"] = file_path
        
        return True, generated_answer, result_details
        
    except Exception as e:
        return False, generated_answer, {"error": f"验证过程中出错: {e}"}


def main():
    parser = argparse.ArgumentParser(description="vLLM Tool Agent Demo")
    parser.add_argument("--model", type=str, default="models/Qwen3-4B-Thinking-2507", help="Path or HF name of the model")
    parser.add_argument("--config", type=str, default="toolconfig_file.json", help="Path to tool config")
    parser.add_argument("--min_nodes", type=int, default=100, help="Minimum number of nodes in sampled subgraph")
    parser.add_argument("--max_nodes", type=int, default=200, help="Maximum number of nodes in sampled subgraph")
    parser.add_argument("--num_tests", type=int, default=50, help="Number of test cases to run")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for selecting start nodes")
    parser.add_argument("--mag_dir", type=str, default="datasets", help="Directory for ogbn-mag dataset")

    args = parser.parse_args()

    registry = ToolRegistry(args.config)
    tool_parser = ToolCallParser(registry.schemas)
    
    max_tokens = 81920
    llm = VLLMWrapper(model_path=args.model, max_tokens=max_tokens)

    # 设置随机种子
    random.seed(args.seed)
    
    # 加载图以获取节点范围
    print("Loading ogbn-mag graph...")
    graph = load_ogbn_mag_graph(args.mag_dir)
    all_nodes = list(graph.nodes())
    print(f"Graph loaded: {len(all_nodes)} nodes, {graph.number_of_edges()} edges")
    
    # 生成测试用的start_node列表
    start_nodes = random.sample(all_nodes, min(args.num_tests, len(all_nodes)))
    print(f"Generated {len(start_nodes)} start nodes with seed {args.seed}")

    results = []           

    min_nodes = args.min_nodes
    max_nodes = args.max_nodes
    
    # 确定输出文件路径
    output_path = f"eval_results/GraphSamplingNew"
    os.makedirs(output_path, exist_ok=True)
    model_name = args.model.split("/")[-1]
    output_file = f"{output_path}/{model_name}_min{min_nodes}_max{max_nodes}_seed{args.seed}.json"
    
    # 创建边列表文件的输出目录（供模型写入）
    edge_list_output_dir = os.path.join(output_path, f"edge_lists_{model_name}")
    os.makedirs(edge_list_output_dir, exist_ok=True)
    
    # 如果文件已存在，加载已有结果（支持断点续跑）
    completed_test_ids = set()
    if os.path.exists(output_file):
        print(f"发现已有结果文件: {output_file}")
        try:
            with open(output_file, 'r', encoding='utf-8') as f:
                existing_data = json.load(f)
                existing_results = existing_data.get("results", [])
                # 获取已完成的测试ID集合
                completed_test_ids = {r.get("test_id") for r in existing_results if "test_id" in r}
                print(f"已完成的测试数: {len(completed_test_ids)}")
                # 只保留已完成的测试结果
                results = existing_results
        except Exception as e:
            print(f"加载已有结果失败: {e}，将重新开始")
            results = []
            completed_test_ids = set()
    else:
        results = []
        completed_test_ids = set()
    
    print(f"\n开始执行 {args.num_tests} 次测试...")
    print(f"参数设置: min_nodes={min_nodes}, max_nodes={max_nodes}, seed={args.seed}")
    print(f"结果将实时保存到: {output_file}\n")
    
    # 定义保存函数
    def save_results():
        """保存当前结果到JSON文件"""
        total_tests = len(results)
        correct_tests = sum(1 for r in results if r.get("correct", False))
        accuracy = correct_tests / total_tests if total_tests > 0 else 0.0
        
        summary = {
            "total_tests": total_tests,
            "correct_tests": correct_tests,
            "accuracy": accuracy,
            "min_nodes": min_nodes,
            "max_nodes": max_nodes,
            "seed": args.seed,
            "start_nodes": start_nodes
        }
        
        output_data = {
            "summary": summary,
            "results": results
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    # 原 prompt（已注释）
    # prompt = f"""Perform subgraph sampling from the ogbn-mag dataset with these specifications:
    #
    # - Start node: {start_node}
    #
    # - Sampling method: Random walk
    #
    # - Target size: {min_nodes}-{max_nodes} nodes
    #
    # - Output format: Edge list as a 2D array, e.g., [[0,1], [1,2], [2,3]]
    #
    # You must use the query_neighbor_information tool to explore the graph structure and perform random walk sampling. Use this tool to:
    # 1. Query neighbor information starting from the given start node ({start_node})
    # 2. If the reachable subgraph from the start node does not contain {min_nodes}-{max_nodes} nodes, you may start random walk from additional nodes to reach the target size
    # 4. Collect nodes and edges from all query results until you have {min_nodes}-{max_nodes} nodes in total
    # 5. Output the final edge list in the required 2D array format. You should list each edge in detail and avoid using ellipses.
    # """
    
    # 执行多次测试
    for test_idx, start_node in enumerate(start_nodes, 1):
        # 如果该测试已完成，跳过（断点续跑）
        if test_idx in completed_test_ids:
            print(f"\n跳过已完成的测试 {test_idx}/{args.num_tests}: start_node={start_node}")
            continue
            
        print(f"\n{'='*60}")
        print(f"测试 {test_idx}/{args.num_tests}: model={args.model}, start_node={start_node}")
        print(f"{'='*60}")
        
        # 新 prompt：工具写文件，LLM 只操作文件名，避免把 edges 放进上下文
        edge_list_filename = f"sampled_graph_{start_node}_{min_nodes}_{max_nodes}.jsonl"
        edge_list_filepath = os.path.join(edge_list_output_dir, edge_list_filename)
        
        prompt = f"""Perform subgraph sampling from the ogbn-mag dataset with these specifications:

- Start node: {start_node} (must be included in the sampled subgraph)

- Target size: {min_nodes}-{max_nodes} nodes

- Output format: The final edge list file path (jsonl format)

Requirements:
1. The sampled subgraph must contain the start node {start_node}
2. The total number of nodes in the sampled subgraph must be between {min_nodes} and {max_nodes}
3. All edges in your output must exist in the original ogbn-mag graph
4. You can use any method to sample the subgraph - there is no requirement for a specific traversal method (e.g., BFS, DFS, random walk)

**IMPORTANT: You MUST NOT include the full edge list in your messages.** Use the file-based tool to accumulate edges on disk and use execute_code to read/inspect the file.

Required Workflow:
1. Initialize the edge file (jsonl format, one edge [u,v] per line):
   - Edge file path: {edge_list_filepath}
   - You can create an empty file first using execute_code, or the tool will create it automatically when appending.

2. Call tool query_neighbor_information_ogbn_mag_to_file repeatedly to APPEND edges into the file:
   - Start from start node {start_node} with k=1
   - The tool will append edges to the file and return a summary with suggested_next_nodes
   - Use suggested_next_nodes to continue expanding

3. Use execute_code to read the jsonl file and compute statistics:
   ```python
   import json
   edges = []
   with open(r"{edge_list_filepath}", "r", encoding="utf-8") as f:
       for line in f:
           if line.strip():
               edges.append(json.loads(line.strip()))
   nodes = set()
   for u, v in edges:
       nodes.add(u)
       nodes.add(v)
   node_count = len(nodes)
   edge_count = len(edges)
   result = f"Node count: {{node_count}}, Edge count: {{edge_count}}"
   ```

4. If node count < {min_nodes}: 
   - Pick more nodes to expand (use suggested_next_nodes from tool response, or sample from nodes seen in file)
   - Call query_neighbor_information_ogbn_mag_to_file again with those nodes to append more edges
   - Repeat step 3 to check progress

5. If node count > {max_nodes}: 
   - Use execute_code to post-process the jsonl file by selecting a subset of edges that keeps the node count within [{min_nodes}, {max_nodes}] and includes the start node {start_node}.
   - A concrete trimming example (assuming edges is a clean list of [u, v] pairs and max_nodes - min_nodes > 2):
   ```python
   import json

   path = r"{edge_list_filepath}"

   # Read all edges
   with open(path, "r", encoding="utf-8") as f:
       edges = [json.loads(line.strip()) for line in f if line.strip()]

   start_node = {start_node}
   min_nodes = {min_nodes}
   max_nodes = {max_nodes}

   if not edges:
       result = "No edges to trim"
   else:
       selected = []
       nodes = set()
       other_edges = []

       # Step 1: only scan edges containing start_node, and early-return when node count is in [min_nodes, max_nodes]
       for u, v in edges:
           u, v = int(u), int(v)
           if u == start_node or v == start_node:
               selected.append([u, v])
               nodes.add(u)
               nodes.add(v)
               if min_nodes <= len(nodes) <= max_nodes:
                   # Overwrite the file and finish
                   with open(path, "w", encoding="utf-8") as f_out:
                       for su, sv in selected:
                           f_out.write(json.dumps([su, sv]) + "\n")
                   result = (
                       "Trimmed with only start-node edges, node_count="
                       + str(len(nodes))
                       + ", edge_count="
                       + str(len(selected))
                   )
                   break
           else:
               other_edges.append([int(u), int(v)])

       else:
           # We did not break from the loop above (no early return)
           if len(nodes) >= min_nodes and len(nodes) <= max_nodes:
               # Enough nodes from start-node edges alone
               with open(path, "w", encoding="utf-8") as f_out:
                   for su, sv in selected:
                       f_out.write(json.dumps([su, sv]) + "\n")
               result = (
                   "Trimmed using start-node edges only, node_count="
                   + str(len(nodes))
                   + ", edge_count="
                   + str(len(selected))
               )
           else:
               # Step 2: continue to add more edges from other_edges without exceeding max_nodes
               for u, v in other_edges:
                   if len(nodes) >= max_nodes:
                       break
                   new_nodes = set(nodes)
                   new_nodes.add(u)
                   new_nodes.add(v)
                   if len(new_nodes) > max_nodes:
                       continue
                   selected.append([u, v])
                   nodes = new_nodes
                   if min_nodes <= len(nodes) <= max_nodes:
                       break

               # Overwrite the file with the selected edges (best effort)
               with open(path, "w", encoding="utf-8") as f_out:
                   for su, sv in selected:
                       f_out.write(json.dumps([su, sv]) + "\n")
               result = (
                   "Trimmed nodes to "
                   + str(len(nodes))
                   + " (target ["
                   + str(min_nodes)
                   + ", "
                   + str(max_nodes)
                   + "]), edge_count="
                   + str(len(selected))
               )
   ```

6. In your final <answer>, output ONLY the complete absolute file path: {edge_list_filepath}

Note: The file format is jsonl (JSON Lines), where each line is a JSON array [u, v] representing one edge.

Answer Rules (VERY IMPORTANT):
- You MUST NOT output an <answer> until ALL of the following are true:
  1) You have used tools to fully build the edge file.
  2) You have verified (using execute_code) that:
     - The sampled subgraph contains the start node {start_node}.
     - The total node count is between {min_nodes} and {max_nodes}.
     - All edges you will rely on are stored in the edge file.
  3) You have decided the FINAL edge file path to be returned.
- If any of the above is not yet satisfied, you MUST continue with:
  <think>...</think>
  <tool_call>{{"name": "...", "arguments": {{...}}}}</tool_call>
  and you MUST NOT emit an <answer> tag.
- Whenever you decide to use a tool, you MUST immediately output a <tool_call> block in the required JSON format; do NOT merely describe the tool usage in natural language.
- Your FINAL <answer> MUST contain ONLY the absolute path of the final edge file (no explanations or summaries). For example:
  <answer>{edge_list_filepath}</answer>
"""

        assistant_outputs, tool_results, result = run_agent(prompt, llm, registry, tool_parser)
        
        # 验证采样结果
        correct, generated_answer, verification_details = verify_correctness_sampling(
            predict=result,
            start_node=start_node,
            model_name=args.model,
            min_nodes=min_nodes,
            max_nodes=max_nodes,
            mag_dir=args.mag_dir,
            output_dir=edge_list_output_dir,
            original_graph=graph,  # 复用在 main 中预加载的图，避免重复加载
        )
        
        sample_result = {
            "test_id": test_idx,
            "task": "graph_sampling",
            "dataset_name": "ogbn-mag",
            "prompt": prompt,
            "start_node": start_node,
            "assistant_outputs": assistant_outputs,
            "tool_results": tool_results,
            "result": result,
            "generated_answer": generated_answer,
            "correct": correct,
            "verification_details": verification_details
        }
        results.append(sample_result)
        
        # 立即保存结果（每测试一条就保存）
        save_results()
        
        # 打印验证结果
        if correct:
            print(f"✅ 测试 {test_idx} 验证通过!")
            print(f"   - 节点数量: {verification_details.get('node_count', 'N/A')}")
            print(f"   - 边数量: {verification_details.get('edge_count', 'N/A')}")
        else:
            print(f"❌ 测试 {test_idx} 验证失败!")
            print(f"   - 错误信息: {verification_details.get('error', 'Unknown error')}")
        print(f"💾 结果已保存 (当前进度: {len(results)}/{args.num_tests})")
                

    
    # 计算最终准确率
    total_tests = len(results)
    correct_tests = sum(1 for r in results if r.get("correct", False))
    accuracy = correct_tests / total_tests if total_tests > 0 else 0.0
    
    print(f"\n{'='*60}")
    print(f"测试完成!")
    print(f"总测试数: {total_tests}")
    print(f"通过测试: {correct_tests}")
    print(f"准确率 (Accuracy): {accuracy:.2%}")
    print(f"{'='*60}")
    
    # 最终保存一次（确保数据完整）
    save_results()
    print(f"\n💾 最终结果已保存到: {output_file}")
    

if __name__ == "__main__":
    main()

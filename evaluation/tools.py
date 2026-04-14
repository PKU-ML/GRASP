import json
import torch
import io
import contextlib
from typing import Any, Optional
import re
import networkx as nx
from torch_geometric.datasets import OGB_MAG
import random
import os

from TAGLAS import get_dataset
import datasets


# 数据集缓存字典，以 (data_source, taglas_dir) 为键
_dataset_cache: dict = {}
_train_test_edge_cache: dict = {}
node_sources = ["arxiv", "cora", "pubmed", "wikics", "products"]
link_sources = ["fb15k237", "wn18rr", "ml1m"]

taglas_dir = "datasets/taglas"
grasp_dir = "datasets/GRASP_All"
hard_erdos_graph_dir = "datasets/HardErdos"
mag_dir = "datasets"


def query_graph_information_node(data, data_source, node_index, k):
    row, col = data.edge_index
    current_nodes = torch.tensor([node_index], dtype=row.dtype, device=row.device)
    visited = torch.zeros(data.num_nodes, dtype=torch.bool, device=row.device)
    visited[node_index] = True
    neighbor_information = ""
    hop_index = 1
    for hop in range(k):
        # 先计算下一跳邻居
        out_mask = torch.isin(row, current_nodes)
        in_mask = torch.isin(col, current_nodes)
        next_neighbors = torch.cat([col[out_mask], row[in_mask]]).unique()
        
        # 标记新邻居并过滤
        new_neighbors_mask = ~visited[next_neighbors]
        next_neighbors = next_neighbors[new_neighbors_mask]
        
        if next_neighbors.numel() == 0:
            break

        visited[next_neighbors] = True

        valid_neighbors = next_neighbors[next_neighbors != node_index]
        
        # Directly output the neighbors' information instead of storing them all
        neighbor_information += f"\n{hop_index}-hop neighbor information:\n"
        for idx in valid_neighbors:
            idx_int = int(idx.item())
            node_info = data.x[data.node_map[idx_int]]
            neighbor_information += f"Node index {idx_int}: {node_info}\n"
        
        hop_index += 1
        current_nodes = next_neighbors.unique()

    return neighbor_information


def query_graph_information_link(data, data_source, node_index, k):
    edge_cache_key = (data_source, taglas_dir)
    if edge_cache_key not in _train_test_edge_cache:
        print(f"  [Cache] Loading train/test edges for {data_source} (first time, will be cached)")
        train_test_dataset = datasets.load_dataset("parquet", data_files={'train': f"{grasp_dir}/{data_source}_train.parquet", 'test': f"{grasp_dir}/{data_source}_test.parquet"})
        train_edges = train_test_dataset["train"]["edge_index"]
        test_edges = train_test_dataset["test"]["edge_index"]
        # 将边转换为集合以便快速查找
        train_test_edge_set = set()
        for edges in [train_edges, test_edges]:
            for edge in edges:
                n1, n2 = int(edge[0]), int(edge[1])
                train_test_edge_set.add((n1, n2))
        _train_test_edge_cache[edge_cache_key] = train_test_edge_set
    else:
        print(f"  [Cache] Using cached train/test edges for {data_source}")
    
    train_test_edge_set = _train_test_edge_cache[edge_cache_key]
    
    row, col = data.edge_index
    current_nodes = torch.tensor([node_index], dtype=row.dtype, device=row.device)
    
    visited = torch.zeros(data.num_nodes, dtype=torch.bool, device=row.device)
    visited[node_index] = True
    
    neighbor_information = ""
    hop_index = 1
    for hop in range(k):
        out_mask = torch.isin(row, current_nodes)
        in_mask = torch.isin(col, current_nodes)
        
        # 获取出边和入边的索引
        out_edge_indices = torch.where(out_mask)[0]
        in_edge_indices = torch.where(in_mask)[0]
        
        # 获取下一跳邻居
        next_neighbors = torch.cat([col[out_mask], row[in_mask]]).unique()
        
        # 标记新邻居并过滤
        new_neighbors_mask = ~visited[next_neighbors]
        next_neighbors = next_neighbors[new_neighbors_mask]
        
        if next_neighbors.numel() == 0:
            break
        
        visited[next_neighbors] = True
        
        # 只处理新发现的邻居（当前跳的邻居）
        valid_neighbors = next_neighbors[next_neighbors != node_index]
        
        if valid_neighbors.numel() == 0:
            hop_index += 1
            current_nodes = next_neighbors.unique()
            continue
        
        # 将有效邻居转换为集合以便快速查找
        valid_neighbors_set = set(valid_neighbors.cpu().tolist())
        
        # 输出邻居信息
        neighbor_information += f"\n{hop_index}-hop neighbor information:\n"
        
        # 合并出边和入边的索引，统一处理
        all_edge_indices = torch.cat([out_edge_indices, in_edge_indices]).unique()
        
        # 使用集合记录已处理的边（有向边），避免重复
        processed_edges = set()
        # 记录已输出的节点，限制最多返回10个节点
        outputted_nodes = set()
        max_nodes = 10
        
        # 统一处理所有边（出边和入边）
        for edge_idx in all_edge_indices:
            source = int(row[edge_idx].item())
            target = int(col[edge_idx].item())
            
            # link_sources 是有向边，保持原始方向 (source, target)
            directed_edge = (source, target)
            
            # 如果该边已经处理过，跳过
            if directed_edge in processed_edges:
                continue
            
            # 检查边的两个节点是否都是有效邻居（至少有一个是）
            if source not in valid_neighbors_set and target not in valid_neighbors_set:
                continue
            
            # 限制最多返回10个节点
            if len(outputted_nodes) >= max_nodes:
                break
            
            # 确定要输出的节点（优先输出新邻居）
            node_to_output = None
            if source in valid_neighbors_set and source not in outputted_nodes:
                node_to_output = source
            elif target in valid_neighbors_set and target not in outputted_nodes:
                node_to_output = target
            
            # 如果没有新节点可输出，跳过
            if node_to_output is None:
                continue
            
            processed_edges.add(directed_edge)
            outputted_nodes.add(node_to_output)
            
            # 检查边是否在训练/测试集中（使用有向边）
            is_in_cache = directed_edge in train_test_edge_set
            
            relation = data.edge_attr[data.edge_map[edge_idx]]
            
            # 如果在缓存中，屏蔽关系信息
            if is_in_cache:
                relation_str = "missing"
            else:
                relation_str = str(relation)
            
            # 获取节点信息
            source_info = data.x[data.node_map[source]].replace("Entity in the knowledge graph. ", "").replace("English word and its description. ", "")
            target_info = data.x[data.node_map[target]].replace("Entity in the knowledge graph. ", "").replace("English word and its description. ", "")
            
            neighbor_information += f"Source node {source}: {source_info}\nTarget node {target}: {target_info}\n{relation_str}\n"
        
        hop_index += 1
        current_nodes = next_neighbors.unique()
    
    return neighbor_information


def query_graph_information_naive(graph, data_source, node_index, k):
    """Query k-hop neighbor information for a given node from Erdos graph JSON file.
    
    This method loads a graph from JSON file and queries k-hop neighbors.
    Supports both directed/undirected graphs and weighted/unweighted graphs.
    
    Args:
        node_index: The index of the node to query.
        dataset_name: The dataset name (e.g., 'erdos_graph_1').
        k: The number of hops to query.
        
    Returns:
        A list of tuples (u, v) representing all edges within k-hop.
    """    
    # Check if node exists
    if node_index not in graph.nodes():
        return f"Error: Node {node_index} does not exist in the graph."
    
    # Check if graph is directed
    is_directed = graph.is_directed()
    
    # Collect all edges within k-hop
    all_edges = set()
    visited = set([node_index])
    current_nodes = set([node_index])
    
    for hop in range(k):
        next_neighbors = set()
        
        # Collect neighbors and edges for current hop using networkx edge functions
        for node in current_nodes:
            if is_directed:
                # For directed graphs, use out_edges and in_edges
                # out_edges: edges going out from current node
                for edge in graph.out_edges(node, data=False):
                    source, target = edge
                    all_edges.add((source, target))
                    if target not in visited:
                        next_neighbors.add(target)
                # in_edges: edges coming into current node (reverse direction)
                for edge in graph.in_edges(node, data=False):
                    source, target = edge
                    all_edges.add((source, target))
                    if source not in visited:
                        next_neighbors.add(source)
            else:
                # For undirected graphs, use edges function
                for edge in graph.edges(node, data=False):
                    source, target = edge
                    # For undirected graphs, use normalized representation (smaller node first)
                    normalized_source = min(source, target)
                    normalized_target = max(source, target)
                    all_edges.add((normalized_source, normalized_target))
                    # For undirected graphs, determine which is the neighbor
                    neighbor = target if source == node else source
                    if neighbor not in visited:
                        next_neighbors.add(neighbor)
        
        # Filter out already visited nodes (double-check)
        next_neighbors = next_neighbors - visited
        
        if not next_neighbors:
            break
        
        # Mark new neighbors as visited
        visited.update(next_neighbors)
        
        # Update current nodes for next iteration
        current_nodes = next_neighbors
    
    # Convert to sorted list of tuples
    result = sorted(list(all_edges))
    
    if not result:
        return f"No {k}-hop neighbors found for node {node_index}."
    
    return result


def query_neighbor_information(node_index: int, data_source: str, k: int):
    print(f"  [Tool Exec] Query {k}-hop neighbor information for node {node_index}")
    data_source = data_source.lower()
    hard_erdos_pattern = r'^erdos_graph_(\d+)$'
    back_query_pattern = r'^back_query_(\d+)$'
    
    if data_source in node_sources + link_sources:
        cache_key = (data_source, taglas_dir)
        if cache_key not in _dataset_cache:
            print(f"  [Cache] Loading dataset {data_source} (first time, will be cached)")
            _dataset_cache[cache_key] = get_dataset(data_source, root=taglas_dir)
        else:
            print(f"  [Cache] Using cached dataset {data_source}")
        dataset = _dataset_cache[cache_key]
        data = dataset.data

        if data_source in node_sources:
            return query_graph_information_node(data, data_source, node_index, k)

        elif data_source in link_sources:
            return query_graph_information_link(data, data_source, node_index, k)
    
    elif re.match(hard_erdos_pattern, data_source):
        graph_file_path = f"{hard_erdos_graph_dir}/{data_source}.json"
        try:
            with open(graph_file_path, "r") as f:
                loaded_dict = json.load(f)
        except FileNotFoundError:
            return f"Error: Graph file {graph_file_path} not found."
        except json.JSONDecodeError as e:
            return f"Error: Failed to parse JSON file {graph_file_path}: {e}"
        graph = nx.node_link_graph(loaded_dict, edges="edges")
        return query_graph_information_naive(graph, data_source, node_index, k)

    elif re.match(back_query_pattern, data_source):
        graph_file_path = f"{back_query_graph_dir}/{data_source}.json"
        try:
            with open(graph_file_path, "r") as f:
                loaded_dict = json.load(f)
        except FileNotFoundError:
            return f"Error: Graph file {graph_file_path} not found."
        except json.JSONDecodeError as e:
            return f"Error: Failed to parse JSON file {graph_file_path}: {e}"
        graph = nx.node_link_graph(loaded_dict, edges="edges")
        return query_graph_information_naive(graph, data_source, node_index, k)
    
    elif data_source == "ogbn-mag":
        cache_key = (data_source, mag_dir)
        if cache_key not in _dataset_cache:
            print(f"  [Cache] Loading dataset {data_source} (first time, will be cached)")
            dataset = OGB_MAG(root=mag_dir)
            print("✓ 数据集加载成功")

            hetero_data = dataset[0]  # HeteroData object
            # 手动将 HeteroData 转换为 networkx graph
            # ogbn-mag 是有向图，包含多种节点和边类型
            graph = nx.DiGraph()

            # 收集所有节点（从所有节点类型）
            all_nodes = set()
            for node_type in hetero_data.node_types:
                num_nodes = hetero_data[node_type].num_nodes
                # 为每种节点类型创建唯一的节点ID（使用偏移量）
                node_offset = len(all_nodes)
                nodes = list(range(node_offset, node_offset + num_nodes))
                all_nodes.update(nodes)

            # 添加所有节点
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
                    # 应用偏移量并转换为numpy
                    edge_index_np = edge_index.cpu().numpy()
                    edges = [(int(src_offset + edge_index_np[0, i]), int(dst_offset + edge_index_np[1, i])) 
                            for i in range(edge_index_np.shape[1])]
                    graph.add_edges_from(edges)
            
            _dataset_cache[cache_key] = graph
        else:
            print(f"  [Cache] Using cached graph for {data_source}")
            graph = _dataset_cache[cache_key]

        return query_graph_information_naive(graph, data_source, node_index, k)

    else:
        print(f"Not supported data source: {data_source}")
        return None


def execute_code(code_string: str) -> Any:
    """
    执行代码字符串并返回执行结果。
    
    参考 evalplus 项目中的实现方式（evalplus/gen/util/__init__.py 和 evalplus/eval/__init__.py），
    使用 exec 执行代码。
    
    Args:
        code_string: 要执行的 Python 代码字符串
    Returns:
        如果指定了 return_var，返回该变量的值；否则返回 exec_locals 字典
    """
    print(f"  [Tool Exec] Executing code string")
    
    timeout = 100
    return_var = "result"

    # 参考 evalplus/gen/util/__init__.py 中的 trusted_exec 实现
    exec_globals = {}
    exec_locals = {}
    
    # 使用 swallow_io 来捕获输出（参考 evalplus/eval/utils.py）
    @contextlib.contextmanager
    def swallow_io():
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            with contextlib.redirect_stderr(stream):
                yield
    
    # 如果提供了超时，使用 time_limit（参考 evalplus/eval/utils.py）
    if timeout is not None:
        import signal
        
        class TimeoutException(Exception):
            pass
        
        @contextlib.contextmanager
        def time_limit(seconds: float):
            def signal_handler(signum, frame):
                raise TimeoutException("Timed out!")
            
            signal.setitimer(signal.ITIMER_REAL, seconds)
            signal.signal(signal.SIGALRM, signal_handler)
            try:
                yield
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
        
        with swallow_io():
            with time_limit(timeout):
                exec(code_string, exec_globals, exec_locals)
    else:
        with swallow_io():
            exec(code_string, exec_globals, exec_locals)
    
    # 根据 return_var 参数返回相应的结果
    if return_var is not None:
        if return_var in exec_locals:
            return exec_locals[return_var]
        elif return_var in exec_globals:
            return exec_globals[return_var]
        else:
            raise NameError(f"Variable '{return_var}' not found in executed code")
    else:
        # exec_locals 包含执行代码中定义的所有局部变量
        return exec_locals


    
def query_neighbor_information_ogbn_mag_to_file(
    node_index: int,
    k: int,
    edge_file_path: str,
    max_new_edges: int = 5000,
    seed: int = 0,
):
    """
    ogbn-mag 专用：查询 node_index 的 k-hop 邻域边，并把边追加写入 edge_file_path（jsonl，每行一个 [u,v]）。

    设计目标：避免把大量 edges 通过 tool 返回塞进 LLM context。

    返回值：一个 JSON 字符串，包含：
    - edge_file_path: 写入的文件路径
    - new_edges_written: 本次追加写入边数量
    - approx_new_nodes: 本次边中涉及的节点数（去重）
    - suggested_next_nodes: 建议下一轮继续 query 的节点（小列表，最多 50）
    """
    print(f"  [Tool Exec] Query {k}-hop ogbn-mag neighbors for node {node_index} -> file")

    # Load / cache ogbn-mag graph (nx.DiGraph) exactly like query_neighbor_information does.
    data_source = "ogbn-mag"
    cache_key = (data_source, mag_dir)
    if cache_key not in _dataset_cache:
        print(f"  [Cache] Loading dataset {data_source} (first time, will be cached)")
        dataset = OGB_MAG(root=mag_dir)
        print("✓ 数据集加载成功")

        hetero_data = dataset[0]
        graph = nx.DiGraph()

        all_nodes = set()
        for node_type in hetero_data.node_types:
            num_nodes = hetero_data[node_type].num_nodes
            node_offset = len(all_nodes)
            nodes = list(range(node_offset, node_offset + num_nodes))
            all_nodes.update(nodes)
        graph.add_nodes_from(all_nodes)

        node_type_offsets = {}
        current_offset = 0
        for node_type in hetero_data.node_types:
            node_type_offsets[node_type] = current_offset
            current_offset += hetero_data[node_type].num_nodes

        for edge_type in hetero_data.edge_types:
            src_type, relation, dst_type = edge_type
            edge_index = hetero_data[edge_type].edge_index
            if edge_index is not None and edge_index.numel() > 0:
                src_offset = node_type_offsets[src_type]
                dst_offset = node_type_offsets[dst_type]
                edge_index_np = edge_index.cpu().numpy()
                edges = [
                    (int(src_offset + edge_index_np[0, i]), int(dst_offset + edge_index_np[1, i]))
                    for i in range(edge_index_np.shape[1])
                ]
                graph.add_edges_from(edges)

        _dataset_cache[cache_key] = graph
    else:
        print(f"  [Cache] Using cached graph for {data_source}")
        graph = _dataset_cache[cache_key]

    # Simple k-hop expansion collecting edges, with a hard cap.
    if node_index not in graph.nodes:
        return json.dumps({"error": f"Node {node_index} does not exist in ogbn-mag graph."}, ensure_ascii=False)

    rng = random.Random(seed)
    visited = set([node_index])
    current = set([node_index])
    collected_edges: list[tuple[int, int]] = []

    for _ in range(k):
        nxt = set()
        # shuffle nodes to reduce bias if we hit max_new_edges early
        current_list = list(current)
        rng.shuffle(current_list)
        for n in current_list:
            # out edges
            for u, v in graph.out_edges(n):
                collected_edges.append((int(u), int(v)))
                nxt.add(int(v))
                if len(collected_edges) >= max_new_edges:
                    break
            if len(collected_edges) >= max_new_edges:
                break
            # in edges
            for u, v in graph.in_edges(n):
                collected_edges.append((int(u), int(v)))
                nxt.add(int(u))
                if len(collected_edges) >= max_new_edges:
                    break
            if len(collected_edges) >= max_new_edges:
                break
        nxt = nxt - visited
        if not nxt or len(collected_edges) >= max_new_edges:
            break
        visited |= nxt
        current = nxt

    # Ensure parent dir exists
    os.makedirs(os.path.dirname(edge_file_path), exist_ok=True)

    # Append edges as jsonl, one edge per line: [u, v]
    with open(edge_file_path, "a", encoding="utf-8") as f:
        for u, v in collected_edges:
            f.write(json.dumps([u, v]) + "\n")

    node_set = set()
    for u, v in collected_edges:
        node_set.add(u)
        node_set.add(v)

    # Suggest next nodes: a small random subset of newly seen nodes
    suggested = list(node_set)
    rng.shuffle(suggested)
    suggested = suggested[:50]

    return json.dumps(
        {
            "edge_file_path": edge_file_path,
            "new_edges_written": len(collected_edges),
            "approx_new_nodes": len(node_set),
            "suggested_next_nodes": suggested,
        },
        ensure_ascii=False,
    )



if __name__ == "__main__":
    data_source = "ml1m"
    node_index = 3884
    k = 1
    neighbor_info = query_neighbor_information(node_index=node_index, data_source=data_source, k=1)
    print(neighbor_info)
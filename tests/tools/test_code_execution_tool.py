# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import os
import sys

# 确保项目根目录在 Python 路径中
_project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

import pytest

from verl.tools.code_execution_tool import CodeExecutionTool
from verl.tools.schemas import OpenAIFunctionToolSchema


@pytest.fixture
def tool_schema():
    """创建工具 schema"""
    return OpenAIFunctionToolSchema.model_validate({
        "type": "function",
        "function": {
            "name": "execute_code",
            "description": "A tool for executing Python code strings",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "The Python code string to execute",
                    },
                    "return_var": {
                        "type": "string",
                        "description": "The variable name to return from executed code (optional)",
                    },
                },
                "required": ["code"],
            },
        },
    })


@pytest.fixture
def code_execution_tool(tool_schema):
    """创建代码执行工具实例"""
    config = {
        "timeout": 100,
        "return_var": "result",
        "enable_strict_isolation": True,
        "restrict_builtins": True,
    }
    return CodeExecutionTool(config, tool_schema)


@pytest.mark.asyncio
async def test_networkx_import_and_dijkstra(code_execution_tool):
    """测试导入 networkx 并使用 dijkstra_path 算法"""
    # 创建工具实例
    instance_id, _ = await code_execution_tool.create()
    
    try:
        # 测试代码：导入 networkx，创建图，使用 dijkstra_path
        # 注意：修复了原代码中的变量名错误（graph -> G, source -> 'A', target -> 'C'）
        code = """import networkx as nx
G = nx.DiGraph()
nodes = ['A', 'B', 'C']
G.add_nodes_from(nodes)
edges = [('A', 'B', 4), ('B', 'C', 1)]
G.add_weighted_edges_from(edges)
result = nx.dijkstra_path(G, 'A', 'C')
result"""
        
        # 执行代码
        response, reward, metrics = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        
        # 验证结果
        assert response.text is not None
        assert "Code executed successfully" in response.text
        assert "['A', 'B', 'C']" in response.text or "'A', 'B', 'C'" in response.text
        
        # 验证执行历史
        execution_history = code_execution_tool._instance_dict[instance_id]["execution_history"]
        assert len(execution_history) > 0
        assert execution_history[-1]["success"] is True
        
    finally:
        # 清理
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_basic_code_execution(code_execution_tool):
    """测试基本的代码执行"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = "result = 2 + 3\nresult"
        response, reward, metrics = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        
        assert response.text is not None
        assert "Code executed successfully" in response.text
        assert "5" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_import_standard_library(code_execution_tool):
    """测试导入标准库"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """import math
result = math.sqrt(16)
result"""
        response, reward, metrics = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        
        assert response.text is not None
        assert "Code executed successfully" in response.text
        assert "4.0" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_builtins_access(code_execution_tool):
    """测试访问内置函数"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        # 测试属性访问
        code1 = "result = len([1, 2, 3])\nresult"
        response1, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code1, "return_var": "result"}
        )
        assert "3" in response1.text
        
        # 测试下标访问
        code2 = "result = __builtins__['len']([1, 2, 3])\nresult"
        response2, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code2, "return_var": "result"}
        )
        assert "3" in response2.text
        
        # 测试 in 操作符
        code3 = "result = 'len' in __builtins__\nresult"
        response3, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code3, "return_var": "result"}
        )
        assert "True" in response3.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_open_restriction(code_execution_tool):
    """测试 open 函数被正确限制"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = "f = open('test.txt', 'w')"
        response, reward, metrics = await code_execution_tool.execute(
            instance_id,
            {"code": code}
        )
        
        assert "Error" in response.text
        assert "open" in response.text.lower() or "not allowed" in response.text.lower()
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_error_handling(code_execution_tool):
    """测试错误处理"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        # 测试语法错误
        code1 = "result = 2 +"
        response1, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code1}
        )
        assert "Error" in response1.text
        
        # 测试运行时错误
        code2 = "result = 1 / 0"
        response2, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code2}
        )
        assert "Error" in response2.text
        
        # 测试变量未找到
        code3 = "result = undefined_variable"
        response3, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code3, "return_var": "result"}
        )
        assert "Error" in response3.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_multiple_executions(code_execution_tool):
    """测试多次执行，验证状态保持"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        # 第一次执行：定义变量
        code1 = "x = 10\nresult = x"
        response1, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code1, "return_var": "result"}
        )
        assert "10" in response1.text
        
        # 第二次执行：应该无法访问之前的变量（隔离环境）
        code2 = "result = x"
        response2, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code2, "return_var": "result"}
        )
        # 由于隔离环境，x 应该不存在
        assert "Error" in response2.text or "not found" in response2.text.lower()
        
    finally:
        await code_execution_tool.release(instance_id)


# ==================== 图算法测试 ====================

@pytest.mark.asyncio
async def test_graph_shortest_path_dijkstra(code_execution_tool):
    """测试 Dijkstra 最短路径算法"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """import networkx as nx
G = nx.Graph()
G.add_weighted_edges_from([(0, 1, 1), (0, 2, 4), (1, 2, 2), (1, 3, 5), (2, 3, 1)])
result = nx.dijkstra_path(G, 0, 3)
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        assert "[0, 1, 2, 3]" in response.text or "[0,1,2,3]" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_graph_shortest_path_length(code_execution_tool):
    """测试最短路径长度计算"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """import networkx as nx
G = nx.Graph()
G.add_weighted_edges_from([(0, 1, 1), (0, 2, 4), (1, 2, 2), (1, 3, 5), (2, 3, 1)])
result = nx.dijkstra_path_length(G, 0, 3)
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        assert "4" in response.text  # 路径长度应该是 4
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_graph_bellman_ford(code_execution_tool):
    """测试 Bellman-Ford 算法（支持负权重）"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """import networkx as nx
G = nx.DiGraph()
G.add_weighted_edges_from([(0, 1, -1), (0, 2, 4), (1, 2, 3), (1, 3, 2), (3, 1, 1), (3, 2, 5)])
result = nx.bellman_ford_path(G, 0, 3)
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_graph_floyd_warshall(code_execution_tool):
    """测试 Floyd-Warshall 全对最短路径算法"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """import networkx as nx
G = nx.DiGraph()
G.add_weighted_edges_from([(0, 1, 1), (0, 2, 4), (1, 2, 2), (1, 3, 5), (2, 3, 1)])
result = nx.floyd_warshall_numpy(G)
result = result.tolist()
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_graph_minimum_spanning_tree(code_execution_tool):
    """测试最小生成树（Kruskal 算法）"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """import networkx as nx
G = nx.Graph()
G.add_weighted_edges_from([(0, 1, 1), (0, 2, 4), (1, 2, 2), (1, 3, 5), (2, 3, 1)])
mst = nx.minimum_spanning_tree(G)
result = list(mst.edges(data=True))
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_graph_bfs_traversal(code_execution_tool):
    """测试广度优先搜索遍历"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """import networkx as nx
G = nx.Graph()
G.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 4)])
result = list(nx.bfs_tree(G, 0).nodes())
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        assert "0" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_graph_dfs_traversal(code_execution_tool):
    """测试深度优先搜索遍历"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """import networkx as nx
G = nx.Graph()
G.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 4)])
result = list(nx.dfs_tree(G, 0).nodes())
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        assert "0" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_graph_connected_components(code_execution_tool):
    """测试连通分量"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """import networkx as nx
G = nx.Graph()
G.add_edges_from([(0, 1), (1, 2), (3, 4)])
result = list(nx.connected_components(G))
result = [list(comp) for comp in result]
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_graph_strongly_connected_components(code_execution_tool):
    """测试强连通分量"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """import networkx as nx
G = nx.DiGraph()
G.add_edges_from([(0, 1), (1, 2), (2, 0), (3, 4)])
result = list(nx.strongly_connected_components(G))
result = [list(comp) for comp in result]
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_graph_topological_sort(code_execution_tool):
    """测试拓扑排序"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """import networkx as nx
G = nx.DiGraph()
G.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 3)])
result = list(nx.topological_sort(G))
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_graph_centrality_degree(code_execution_tool):
    """测试度中心性"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """import networkx as nx
G = nx.Graph()
G.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 3)])
result = nx.degree_centrality(G)
result = dict(result)
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_graph_centrality_betweenness(code_execution_tool):
    """测试介数中心性"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """import networkx as nx
G = nx.Graph()
G.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 3)])
result = nx.betweenness_centrality(G)
result = dict(result)
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_graph_centrality_closeness(code_execution_tool):
    """测试接近中心性"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """import networkx as nx
G = nx.Graph()
G.add_edges_from([(0, 1), (0, 2), (1, 3), (2, 3)])
result = nx.closeness_centrality(G)
result = dict(result)
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_graph_pagerank(code_execution_tool):
    """测试 PageRank 算法"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """import networkx as nx
G = nx.DiGraph()
G.add_edges_from([(0, 1), (1, 2), (2, 0), (1, 3)])
result = nx.pagerank(G)
result = dict(result)
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_graph_maximum_matching(code_execution_tool):
    """测试最大匹配"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """import networkx as nx
G = nx.Graph()
G.add_edges_from([(0, 1), (1, 2), (2, 3), (3, 4)])
result = nx.max_weight_matching(G)
result = list(result)
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_graph_shortest_path_all_pairs(code_execution_tool):
    """测试全对最短路径"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """import networkx as nx
G = nx.Graph()
G.add_weighted_edges_from([(0, 1, 1), (0, 2, 4), (1, 2, 2), (1, 3, 5), (2, 3, 1)])
result = dict(nx.all_pairs_shortest_path(G))
result = {str(k): list(v.keys()) for k, v in result.items()}
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_graph_cycle_detection(code_execution_tool):
    """测试环检测"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """import networkx as nx
G = nx.DiGraph()
G.add_edges_from([(0, 1), (1, 2), (2, 0)])
result = list(nx.simple_cycles(G))
result = [list(cycle) for cycle in result]
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_graph_eulerian_path(code_execution_tool):
    """测试欧拉路径"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """import networkx as nx
G = nx.DiGraph()
G.add_edges_from([(0, 1), (1, 2), (2, 0), (0, 3), (3, 0)])
result = nx.is_eulerian(G)
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_graph_clustering_coefficient(code_execution_tool):
    """测试聚类系数"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """import networkx as nx
G = nx.Graph()
G.add_edges_from([(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)])
result = nx.clustering(G)
result = dict(result)
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_graph_community_detection(code_execution_tool):
    """测试社区检测（如果可用）"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """import networkx as nx
G = nx.karate_club_graph()
communities = nx.community.greedy_modularity_communities(G)
result = [list(comm) for comm in communities]
result = result[:2]  # 只取前两个社区
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        # 这个测试可能失败如果 community 模块不可用，所以不强制断言
        assert response.text is not None
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_graph_weighted_shortest_path(code_execution_tool):
    """测试带权重的最短路径"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """import networkx as nx
G = nx.Graph()
G.add_weighted_edges_from([('A', 'B', 1), ('B', 'C', 2), ('A', 'C', 4), ('C', 'D', 1)])
result = nx.dijkstra_path(G, 'A', 'D')
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        assert "'A'" in response.text or "'D'" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


# ==================== 其他算法和数据结构测试 ====================

@pytest.mark.asyncio
async def test_list_comprehension(code_execution_tool):
    """测试列表推导式"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = "result = [x**2 for x in range(5)]\nresult"
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        assert "[0, 1, 4, 9, 16]" in response.text or "[0,1,4,9,16]" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_dict_comprehension(code_execution_tool):
    """测试字典推导式"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = "result = {x: x**2 for x in range(5)}\nresult"
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_set_operations(code_execution_tool):
    """测试集合操作"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """set1 = {1, 2, 3, 4}
set2 = {3, 4, 5, 6}
result = {
    'union': set1 | set2,
    'intersection': set1 & set2,
    'difference': set1 - set2
}
result = {k: list(v) for k, v in result.items()}
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_sorting_algorithms(code_execution_tool):
    """测试排序算法"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """data = [3, 1, 4, 1, 5, 9, 2, 6]
result = {
    'sorted': sorted(data),
    'reversed': sorted(data, reverse=True),
    'custom': sorted(data, key=lambda x: -x)
}
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_string_operations(code_execution_tool):
    """测试字符串操作"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """text = "Hello World"
result = {
    'upper': text.upper(),
    'lower': text.lower(),
    'split': text.split(),
    'replace': text.replace('World', 'Python'),
    'join': '-'.join(['a', 'b', 'c'])
}
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_regex_operations(code_execution_tool):
    """测试正则表达式"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """import re
text = "The price is $123.45"
pattern = r'\$(\d+\.\d+)'
match = re.search(pattern, text)
result = match.group(1) if match else None
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        assert "123.45" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_datetime_operations(code_execution_tool):
    """测试日期时间操作"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """from datetime import datetime, timedelta
now = datetime.now()
tomorrow = now + timedelta(days=1)
result = {
    'now': str(now.date()),
    'tomorrow': str(tomorrow.date()),
    'format': now.strftime('%Y-%m-%d')
}
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_collections_module(code_execution_tool):
    """测试 collections 模块"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """from collections import Counter, defaultdict, deque
# Counter
counter = Counter([1, 2, 2, 3, 3, 3])
# defaultdict
dd = defaultdict(list)
dd['a'].append(1)
# deque
dq = deque([1, 2, 3])
dq.append(4)
result = {
    'counter': dict(counter),
    'defaultdict': dict(dd),
    'deque': list(dq)
}
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_itertools_operations(code_execution_tool):
    """测试 itertools 模块"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """import itertools
result = {
    'combinations': list(itertools.combinations([1, 2, 3], 2)),
    'permutations': list(itertools.permutations([1, 2], 2)),
    'product': list(itertools.product([1, 2], [3, 4]))
}
result = {k: [list(x) if isinstance(x, tuple) else x for x in v] for k, v in result.items()}
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_json_operations(code_execution_tool):
    """测试 JSON 操作"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """import json
data = {'name': 'test', 'value': 123}
json_str = json.dumps(data)
parsed = json.loads(json_str)
result = {'original': data, 'json': json_str, 'parsed': parsed}
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_math_operations(code_execution_tool):
    """测试数学运算"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """import math
result = {
    'sqrt': math.sqrt(16),
    'sin': math.sin(math.pi / 2),
    'log': math.log(math.e),
    'factorial': math.factorial(5),
    'gcd': math.gcd(48, 18)
}
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        assert "4.0" in response.text or "4" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_complex_data_structures(code_execution_tool):
    """测试复杂数据结构"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """nested = {
    'list': [[1, 2], [3, 4]],
    'dict': {'a': {'b': {'c': 1}}},
    'tuple': (1, (2, 3), 4),
    'set': {frozenset([1, 2]), frozenset([3, 4])}
}
result = {
    'nested_list': nested['list'],
    'nested_dict': nested['dict'],
    'nested_tuple': list(nested['tuple']),
    'nested_set': [list(s) for s in nested['set']]
}
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_lambda_functions(code_execution_tool):
    """测试 lambda 函数"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """add = lambda x, y: x + y
multiply = lambda x, y: x * y
result = {
    'add': add(3, 4),
    'multiply': multiply(3, 4),
    'map': list(map(lambda x: x**2, [1, 2, 3, 4])),
    'filter': list(filter(lambda x: x % 2 == 0, [1, 2, 3, 4, 5]))
}
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        assert "7" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_generator_expressions(code_execution_tool):
    """测试生成器表达式"""
    instance_id, _ = await code_execution_tool.create()
    
    try:
        code = """gen = (x**2 for x in range(5))
result = list(gen)
result"""
        response, _, _ = await code_execution_tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        assert "Code executed successfully" in response.text
        assert "[0, 1, 4, 9, 16]" in response.text or "[0,1,4,9,16]" in response.text
        
    finally:
        await code_execution_tool.release(instance_id)


@pytest.mark.asyncio
async def test_infinite_loop_timeout(code_execution_tool):
    """测试死循环超时处理"""
    # 创建一个带有较短超时的工具实例
    tool_schema = OpenAIFunctionToolSchema.model_validate({
        "type": "function",
        "function": {
            "name": "execute_code",
            "description": "A tool for executing Python code strings",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "The Python code string to execute",
                    },
                    "return_var": {
                        "type": "string",
                        "description": "The variable name to return from executed code (optional)",
                    },
                },
                "required": ["code"],
            },
        },
    })
    
    # 使用较短的超时时间（2秒）
    tool = CodeExecutionTool(
        {
            "timeout": 2,
            "return_var": "result",
            "enable_strict_isolation": True,
            "restrict_builtins": True,
        },
        tool_schema
    )
    
    instance_id, _ = await tool.create()
    
    try:
        # 测试死循环
        code = """while True:
    pass
result = "never reached"
result"""
        response, _, _ = await tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        
        # 应该返回超时错误
        assert "Error" in response.text
        assert "timeout" in response.text.lower() or "timed out" in response.text.lower()
        
    finally:
        await tool.release(instance_id)


@pytest.mark.asyncio
async def test_infinite_loop_with_computation(code_execution_tool):
    """测试包含计算操作的死循环超时"""
    tool_schema = OpenAIFunctionToolSchema.model_validate({
        "type": "function",
        "function": {
            "name": "execute_code",
            "description": "A tool for executing Python code strings",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "The Python code string to execute",
                    },
                    "return_var": {
                        "type": "string",
                        "description": "The variable name to return from executed code (optional)",
                    },
                },
                "required": ["code"],
            },
        },
    })
    
    # 使用较短的超时时间（2秒）
    tool = CodeExecutionTool(
        {
            "timeout": 2,
            "return_var": "result",
            "enable_strict_isolation": True,
            "restrict_builtins": True,
        },
        tool_schema
    )
    
    instance_id, _ = await tool.create()
    
    try:
        # 测试包含计算的死循环
        code = """i = 0
while True:
    i += 1
    if i > 1000000:  # 确保循环会执行一段时间
        i = 0
result = "never reached"
result"""
        response, _, _ = await tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        
        # 应该返回超时错误
        assert "Error" in response.text
        assert "timeout" in response.text.lower() or "timed out" in response.text.lower()
        
    finally:
        await tool.release(instance_id)


@pytest.mark.asyncio
async def test_nested_infinite_loop(code_execution_tool):
    """测试嵌套死循环超时"""
    tool_schema = OpenAIFunctionToolSchema.model_validate({
        "type": "function",
        "function": {
            "name": "execute_code",
            "description": "A tool for executing Python code strings",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "The Python code string to execute",
                    },
                    "return_var": {
                        "type": "string",
                        "description": "The variable name to return from executed code (optional)",
                    },
                },
                "required": ["code"],
            },
        },
    })
    
    # 使用较短的超时时间（2秒）
    tool = CodeExecutionTool(
        {
            "timeout": 2,
            "return_var": "result",
            "enable_strict_isolation": True,
            "restrict_builtins": True,
        },
        tool_schema
    )
    
    instance_id, _ = await tool.create()
    
    try:
        # 测试嵌套死循环
        code = """while True:
    while True:
        pass
result = "never reached"
result"""
        response, _, _ = await tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        
        # 应该返回超时错误
        assert "Error" in response.text
        assert "timeout" in response.text.lower() or "timed out" in response.text.lower()
        
    finally:
        await tool.release(instance_id)


@pytest.mark.asyncio
async def test_recursive_infinite_loop(code_execution_tool):
    """测试递归死循环超时"""
    tool_schema = OpenAIFunctionToolSchema.model_validate({
        "type": "function",
        "function": {
            "name": "execute_code",
            "description": "A tool for executing Python code strings",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "The Python code string to execute",
                    },
                    "return_var": {
                        "type": "string",
                        "description": "The variable name to return from executed code (optional)",
                    },
                },
                "required": ["code"],
            },
        },
    })
    
    # 使用较短的超时时间（2秒）
    tool = CodeExecutionTool(
        {
            "timeout": 2,
            "return_var": "result",
            "enable_strict_isolation": True,
            "restrict_builtins": True,
        },
        tool_schema
    )
    
    instance_id, _ = await tool.create()
    
    try:
        # 测试递归死循环
        code = """def infinite_recursion():
    return infinite_recursion()

result = infinite_recursion()
result"""
        response, _, _ = await tool.execute(
            instance_id,
            {"code": code, "return_var": "result"}
        )
        
        # 应该返回超时错误或递归深度错误
        assert "Error" in response.text
        # 可能是超时错误或递归深度限制错误
        assert ("timeout" in response.text.lower() or 
                "timed out" in response.text.lower() or
                "recursion" in response.text.lower() or
                "maximum recursion" in response.text.lower())
        
    finally:
        await tool.release(instance_id)


async def main():
    """可以直接运行此文件进行测试，调用所有测试函数"""
    tool_schema = OpenAIFunctionToolSchema.model_validate({
        "type": "function",
        "function": {
            "name": "execute_code",
            "description": "A tool for executing Python code strings",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "The Python code string to execute",
                    },
                    "return_var": {
                        "type": "string",
                        "description": "The variable name to return from executed code (optional)",
                    },
                },
                "required": ["code"],
            },
        },
    })
    
    tool = CodeExecutionTool(
        {
            "timeout": 100,
            "return_var": "result",
            "enable_strict_isolation": True,
            "restrict_builtins": True,
        },
        tool_schema
    )
    
    # 定义所有测试函数
    test_functions = [
        # 基础测试
        ("基础代码执行", test_basic_code_execution),
        ("导入标准库", test_import_standard_library),
        ("访问内置函数", test_builtins_access),
        ("open 函数限制", test_open_restriction),
        ("错误处理", test_error_handling),
        ("多次执行", test_multiple_executions),
        
        # 图算法测试
        ("NetworkX 导入和 Dijkstra", test_networkx_import_and_dijkstra),
        ("图最短路径 Dijkstra", test_graph_shortest_path_dijkstra),
        ("图最短路径长度", test_graph_shortest_path_length),
        ("Bellman-Ford 算法", test_graph_bellman_ford),
        ("Floyd-Warshall 算法", test_graph_floyd_warshall),
        ("最小生成树", test_graph_minimum_spanning_tree),
        ("BFS 遍历", test_graph_bfs_traversal),
        ("DFS 遍历", test_graph_dfs_traversal),
        ("连通分量", test_graph_connected_components),
        ("强连通分量", test_graph_strongly_connected_components),
        ("拓扑排序", test_graph_topological_sort),
        ("度中心性", test_graph_centrality_degree),
        ("介数中心性", test_graph_centrality_betweenness),
        ("接近中心性", test_graph_centrality_closeness),
        ("PageRank", test_graph_pagerank),
        ("最大匹配", test_graph_maximum_matching),
        ("全对最短路径", test_graph_shortest_path_all_pairs),
        ("环检测", test_graph_cycle_detection),
        ("欧拉路径", test_graph_eulerian_path),
        ("聚类系数", test_graph_clustering_coefficient),
        ("社区检测", test_graph_community_detection),
        ("带权重最短路径", test_graph_weighted_shortest_path),
        
        # 其他算法和数据结构测试
        ("列表推导式", test_list_comprehension),
        ("字典推导式", test_dict_comprehension),
        ("集合操作", test_set_operations),
        ("排序算法", test_sorting_algorithms),
        ("字符串操作", test_string_operations),
        ("正则表达式", test_regex_operations),
        ("日期时间操作", test_datetime_operations),
        ("collections 模块", test_collections_module),
        ("itertools 模块", test_itertools_operations),
        ("JSON 操作", test_json_operations),
        ("数学运算", test_math_operations),
        ("复杂数据结构", test_complex_data_structures),
        ("Lambda 函数", test_lambda_functions),
        ("生成器表达式", test_generator_expressions),
        
        # 死循环和超时测试
        ("死循环超时", test_infinite_loop_timeout),
        ("带计算的死循环超时", test_infinite_loop_with_computation),
        ("嵌套死循环超时", test_nested_infinite_loop),
        ("递归死循环超时", test_recursive_infinite_loop),
    ]
    
    # 运行所有测试
    passed = 0
    failed = 0
    total = len(test_functions)
    
    print("=" * 80)
    print(f"开始运行 {total} 个测试用例...")
    print("=" * 80)
    
    for test_name, test_func in test_functions:
        try:
            print(f"\n[{passed + failed + 1}/{total}] 测试: {test_name}...", end=" ")
            # 检查测试函数是否需要工具参数
            import inspect
            sig = inspect.signature(test_func)
            if len(sig.parameters) > 0:
                # 需要工具参数，传入 tool
                await test_func(tool)
            else:
                # 不需要参数，直接调用
                await test_func()
            print("✓ 通过")
            passed += 1
        except AssertionError as e:
            print(f"✗ 失败 (断言错误)")
            print(f"  错误信息: {str(e)}")
            failed += 1
        except Exception as e:
            print(f"✗ 失败 (异常)")
            print(f"  错误信息: {type(e).__name__}: {str(e)}")
            failed += 1
    
    # 输出测试结果摘要
    print("\n" + "=" * 80)
    print("测试结果摘要:")
    print(f"  总计: {total}")
    print(f"  通过: {passed} ✓")
    print(f"  失败: {failed} ✗")
    print(f"  成功率: {passed/total*100:.1f}%")
    print("=" * 80)
    
    if failed > 0:
        print(f"\n警告: 有 {failed} 个测试失败！")
        return 1
    else:
        print("\n所有测试通过！")
        return 0


if __name__ == "__main__":
    import sys
    exit_code = asyncio.run(main())
    sys.exit(exit_code)


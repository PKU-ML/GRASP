import re
import networkx as nx
import ast
import traceback
import json



def is_valid_node_set(node_set):
    if not (node_set and type(node_set) in [list, tuple]):
        return False
    for ele in node_set:
        if ele is None or type(ele) not in [int, str]:
            return False
    return True


def is_valid_edge_set(edge_set):
    if not (edge_set and type(edge_set) in [list, tuple]):
        return False
    for ele in edge_set:
        if not (ele) and type(ele) in [list, tuple]:
            return False
        if len(ele) != 2:
            return False
    return True
        

def is_valid_dominating_set(graph, node_set):
    if not is_valid_node_set(node_set):
        return False
    return nx.is_dominating_set(graph, node_set)
    

def is_maximal_independent_set(graph, node_set):
    if not is_valid_node_set(node_set):
        return False
    
    node_set = set(node_set)

    # For each pair of nodes in the set, they should not be adjacent
    for u in node_set:
        for v in node_set:
            if u != v and graph.has_edge(u, v):
                return False
    
    # For each node outside the set, it must be adjacent to at least one node in the set
    remaining_nodes = set(graph.nodes()) - node_set
    for node in remaining_nodes:
        has_neighbor_in_set = False
        for u in node_set:
            if graph.has_edge(node, u):
                has_neighbor_in_set = True
                break
        if not has_neighbor_in_set:
            return False
    return True


def is_valid_shortest_path(G, path, source, target, shortest_length=None):
    if not is_valid_node_set(path):
        return False
    
    if not path or path[0] != source or path[-1] != target:
        return False
    
    for i in range(len(path) - 1):
        if not G.has_edge(path[i], path[i + 1]):
            return False
    
    path_length = sum(G[path[i]][path[i + 1]].get('weight', 1) for i in range(len(path) - 1))
    
    if shortest_length is None:
        shortest_length = nx.shortest_path_length(G, source=source, target=target, weight='weight')
    return path_length == shortest_length


def is_maximal_weight_matching(G, edge_sequence, maximal_weight=None):
    if not is_valid_edge_set(edge_sequence):
        return False
    
    # Check if the edge sequence forms a valid matching
    vertices_used = set()
    matching_weight = 0
    
    matching = nx.Graph()
    for edge in edge_sequence:
        u, v = edge
        
        # Check if the edge exists in the original graph
        if not G.has_edge(u, v):
            return False
        
        # Check if either vertex is already used in the matching
        if u in vertices_used or v in vertices_used:
            return False
        
        vertices_used.add(u)
        vertices_used.add(v)
    
        matching.add_edge(u, v, weight=G[u][v].get('weight', 1))
        matching_weight += G[u][v].get('weight', 1)
    
    # Check if the matching is maximal (has maximum possible weight)
    if maximal_weight is None:
        optimal_matching = nx.algorithms.matching.max_weight_matching(G, maxcardinality=False)
        maximal_weight = sum(G[u][v].get('weight', 1) for u, v in optimal_matching)
    
    return matching_weight == maximal_weight


def is_bipartite_maximum_matching(G, edge_list, max_matching=None):
    # Check if G is bipartite
    if not nx.is_bipartite(G):
        raise ValueError("The input graph must be bipartite")
    
    if not is_valid_edge_set(edge_list):
        return False

    # Convert edge_list to set for faster lookup
    edge_set = set(tuple(sorted(edge)) for edge in edge_list)
    
    # Check if edges in edge_list exist in G
    for edge in edge_list:
        u, v = edge
        if not G.has_edge(u, v):
            return False
    
    # Check if edge_list forms a valid matching (no common vertices)
    vertices = set()
    for u, v in edge_list:
        if u in vertices or v in vertices:
            return False
        vertices.add(u)
        vertices.add(v)
    
    # Get the maximum matching size using NetworkX's algorithm
    top_nodes, bottom_nodes = nx.bipartite.sets(G)
    if max_matching is None:
        max_matching = nx.bipartite.maximum_matching(G, top_nodes)
    max_matching_size = len(max_matching) // 2  # Divide by 2 because each edge is counted twice
    
    # If our matching has the same size as the maximum matching, it is maximum
    return len(edge_list) == max_matching_size


def extract_graph(info):
    import ast
    is_directed = (info['direction'].lower() == "directed")
    nodes_range = ast.literal_eval(info['nodes'])
    nodes = list(range(nodes_range[0], nodes_range[1]))
    edges = ast.literal_eval(info['edges'])

    if is_directed:
        graph = nx.DiGraph()
    else:
        graph = nx.Graph()
    graph.add_nodes_from(nodes)

    if len(edges[0]) == 2:
        graph.add_edges_from(edges)
    else:
        graph.add_weighted_edges_from(edges)

    return graph


def fix_fracs(string):
    substrs = string.split("\\frac")
    new_str = substrs[0]
    if len(substrs) > 1:
        substrs = substrs[1:]
        for substr in substrs:
            new_str += "\\frac"
            if substr[0] == "{":
                new_str += substr
            else:
                try:
                    assert len(substr) >= 2
                except AssertionError:
                    return string
                a = substr[0]
                b = substr[1]
                if b != "{":
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}{" + b + "}" + post_substr
                    else:
                        new_str += "{" + a + "}{" + b + "}"
                else:
                    if len(substr) > 2:
                        post_substr = substr[2:]
                        new_str += "{" + a + "}" + b + post_substr
                    else:
                        new_str += "{" + a + "}" + b
    string = new_str
    return string


def fix_a_slash_b(string):
    if len(string.split("/")) != 2:
        return string
    a = string.split("/")[0]
    b = string.split("/")[1]
    try:
        a = int(a)
        b = int(b)
        assert string == "{}/{}".format(a, b)
        new_string = "\\frac{" + str(a) + "}{" + str(b) + "}"
        return new_string
    except:
        return string


def remove_right_units(string):
    # "\\text{ " only ever occurs (at least in the val set) when describing units
    if "\\text{ " in string:
        splits = string.split("\\text{ ")
        return splits[0]
    else:
        return string


def fix_sqrt(string):
    if "\\sqrt" not in string:
        return string
    splits = string.split("\\sqrt")
    new_string = splits[0]
    for split in splits[1:]:
        if split[0] != "{":
            a = split[0]
            new_substr = "\\sqrt{" + a + "}" + split[1:]
        else:
            new_substr = "\\sqrt" + split
        new_string += new_substr
    return new_string


def strip_string(string):
    # linebreaks
    string = string.replace("\n", "")

    # remove inverse spaces
    string = string.replace("\\!", "")

    # replace \\ with \
    string = string.replace("\\\\", "\\")

    # replace tfrac and dfrac with frac
    string = string.replace("tfrac", "frac")
    string = string.replace("dfrac", "frac")

    string = string.replace('\\text', '')

    # remove \left and \right
    string = string.replace("\\left", "")
    string = string.replace("\\right", "")

    # Remove circ (degrees)
    string = string.replace("^{\\circ}", "")
    string = string.replace("^\\circ", "")

    # remove dollar signs
    string = string.replace("\\$", "")

    # remove units (on the right)
    string = remove_right_units(string)

    # remove percentage
    string = string.replace("\\%", "")
    string = string.replace("\%", "")  # noqa: W605

    # " 0." equivalent to " ." and "{0." equivalent to "{." Alternatively, add "0" if "." is the start of the string
    string = string.replace(" .", " 0.")
    string = string.replace("{.", "{0.")
    # if empty, return empty string
    if len(string) == 0:
        return string
    if string[0] == ".":
        string = "0" + string

    # to consider: get rid of e.g. "k = " or "q = " at beginning
    if len(string.split("=")) == 2 and len(string.split("=")[0]) <= 2:
        string = string.split("=")[1]

    # fix sqrt3 --> sqrt{3}
    string = fix_sqrt(string)

    # remove spaces
    string = string.replace(" ", "")

    # \frac1b or \frac12 --> \frac{1}{b} and \frac{1}{2}, etc. Even works with \frac1{72} (but not \frac{72}1). Also does a/b --> \\frac{a}{b}
    string = fix_fracs(string)

    # manually change 0.5 --> \frac{1}{2}
    if string == "0.5":
        string = "\\frac{1}{2}"

    # NOTE: X/Y changed to \frac{X}{Y} in dataset, but in simple cases fix in case the model output is X/Y
    string = fix_a_slash_b(string)

    # Remove slash 
    string = string.replace('\\', '')

    return string


def extract_answer(text):
    """Extract the answer from <answer>...</answer> tags."""
    match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None

    
def jaccard_similarity(list1, list2):
    set1 = set(list1)
    set2 = set(list2)
    intersection = set1.intersection(set2)
    union = set1.union(set2)
    if not union:
        return 1.0  # 如果两个集合都是空的，通常定义相似度为1
    return len(intersection) / len(union)


def extract_letters(input_string):
    return ''.join(re.findall(r'[a-zA-Z]', input_string))


def extract_floats(input_string):
    s = input_string.strip()

    try:
        value = float(s)
        return value
    except ValueError:
        pass

    frac_match = re.match(r'frac\s*\{\s*(-?\d+(?:\.\d+)?)\s*\}\s*\{\s*(-?\d+(?:\.\d+)?)\s*\}', s)
    if frac_match and len(frac_match.groups()) >= 2:
        numerator = float(frac_match.group(1))
        denominator = float(frac_match.group(2))
        if denominator != 0:
            return numerator / denominator
        else:
            return None  # 分母为零非法

    div_match = re.match(r'(-?\d+(?:\.\d+)?)\s*/\s*(-?\d+(?:\.\d+)?)$', s)
    if div_match and len(div_match.groups()) >= 2:
        numerator = float(div_match.group(1))
        denominator = float(div_match.group(2))
        if denominator != 0:
            return numerator / denominator
        else:
            return None  # 分母为零非法

    return None


def convert_string_to_set(string):
    if string and not (string.startswith('[') and string.endswith(']')):
        return f'[{string}]'
    return string


def parse_literal_with_names(string):
    """解析包含未加引号标识符的列表/元组字符串。
    
    支持多种格式：
    1. 未加引号的标识符: "[(Node_Alpha, Job_Beta)]" 或 "[Alice, Bob]"
    2. 转义引号: "[(\"Node_Alpha\", \"Job_Beta\")]" 或 "[\"Alice\", \"Bob\"]"
    3. 混合格式: "[(Node_Alpha, \"Job_Beta\")]"
    4. 一维列表: "[Alice]" 或 "[\"Alice\"]" 或 "[Alice, Bob, Charlie]"
    
    例如: 
    - "[(Node_Alpha, Job_Beta), (Node_Gamma, Job_Alpha)]"
      转换为: "[('Node_Alpha', 'Job_Beta'), ('Node_Gamma', 'Job_Alpha')]"
    - "[Alice]" 转换为: "['Alice']"
    - "[\\\"Alice\\\", \\\"Bob\\\"]" 转换为: "['Alice', 'Bob']"
    
    Args:
        string: 包含未加引号标识符的字符串
        
    Returns:
        解析后的Python对象（列表、元组等）
    """
    # 先尝试简单的 ast.literal_eval（如果字符串已经是正确格式）
    try:
        return ast.literal_eval(string)
    except (ValueError, SyntaxError):
        pass
    
    # 预处理：处理不在引号内的 \" 序列（将转义引号转换为正常引号）
    def preprocess_escaped_quotes(text):
        """预处理转义引号：将不在引号内的 \\\" 转换为 \" """
        result = []
        i = 0
        in_quotes = False
        quote_char = None
        
        while i < len(text):
            char = text[i]
            
            # 检查是否是转义引号序列 \"（不在引号内）
            if char == '\\' and i + 1 < len(text) and text[i + 1] in ["'", '"']:
                if not in_quotes:
                    # 不在引号内，将 \" 转换为 "
                    result.append(text[i + 1])  # 只添加引号，跳过反斜杠
                    i += 2
                    continue
                else:
                    # 在引号内，保留转义序列
                    result.append(char)
                    result.append(text[i + 1])
                    i += 2
                    continue
            
            # 处理引号
            if char in ["'", '"']:
                if not in_quotes:
                    in_quotes = True
                    quote_char = char
                elif char == quote_char:
                    in_quotes = False
                    quote_char = None
                result.append(char)
                i += 1
            else:
                result.append(char)
                i += 1
        
        return ''.join(result)
    
    # 如果失败，为未加引号的标识符添加引号
    def replace_identifiers(text):
        """为不在引号内的标识符添加引号"""
        result = []
        i = 0
        in_quotes = False
        quote_char = None
        
        while i < len(text):
            char = text[i]
            
            # 处理转义字符（在引号内）
            if char == '\\' and i + 1 < len(text):
                if in_quotes:
                    result.append(char)
                    result.append(text[i + 1])
                    i += 2
                    continue
                else:
                    # 不在引号内，可能是不完整的转义序列，保留它
                    result.append(char)
                    i += 1
                    continue
            
            # 处理引号
            if char in ["'", '"']:
                if not in_quotes:
                    in_quotes = True
                    quote_char = char
                elif char == quote_char:
                    in_quotes = False
                    quote_char = None
                result.append(char)
                i += 1
            elif in_quotes:
                # 在引号内，直接添加
                result.append(char)
                i += 1
            else:
                # 不在引号中，检查是否是标识符的开始
                if re.match(r'[a-zA-Z_]', char):
                    start = i
                    while i < len(text) and re.match(r'[a-zA-Z0-9_]', text[i]):
                        i += 1
                    identifier = text[start:i]
                    result.append(f"'{identifier}'")
                else:
                    result.append(char)
                    i += 1
        
        return ''.join(result)
    
    try:
        # 先预处理转义引号
        preprocessed = preprocess_escaped_quotes(string)
        # 再处理未加引号的标识符
        fixed_string = replace_identifiers(preprocessed)
        return ast.literal_eval(fixed_string)
    except (ValueError, SyntaxError) as e:
        raise ValueError(f"无法解析字符串: {string}. 错误: {e}")


def set_score(golden_set, generated_set):
    if len(golden_set):
        if is_valid_node_set(generated_set):
            return jaccard_similarity(golden_set, generated_set)
        else:
            return 0
    else:
        return (len(generated_set) == 0)
    

def mapping_names_to_node_list(name_list, info):
    mappings = json.loads(info["name_to_id_mapping"])
    id_list = []
    for name in name_list:
        if type(name) != str:
            return None
        if name not in mappings:
            return None
        id_list.append(int(mappings[name]))
    return id_list


def mapping_names_to_edge_list(name_list, info):
    mappings = json.loads(info["name_to_id_mapping"])
    id_list = []
    for edges in name_list:
        if type(edges) not in [list, tuple]:
            return None
        if len(edges) != 2:
            return None
        if type(edges[0]) != str or type(edges[1]) != str:
            return None
        if edges[0] not in mappings or edges[1] not in mappings:
            return None
        id_list.append([
            int(mappings[edges[0]]),
            int(mappings[edges[1]])
        ])
    return id_list


def equal_function(question, generated_answer, golden_answer, info):
    label = False
    
    if not generated_answer or not golden_answer:
        return generated_answer, golden_answer, label

    task = info["task"]

    ## Shortcut
    if generated_answer.strip().lower() == golden_answer.strip().lower():
        label = True
        return generated_answer, golden_answer, label

    ## float
    if task in ['global_efficiency', 'maximum_flow', 'closeness_centrality']:
        golden_number = extract_floats(golden_answer)
        generated_number = extract_floats(generated_answer)

        if golden_number is not None and generated_number is not None:
            label = (abs(golden_number - generated_number) < 1e-3)
        else:
            label = False
            print(f'Float number evaluation errors {generated_answer}, {golden_answer}')
        return generated_answer, golden_answer, label

    # set without verifier
    elif task in ['common_neighbor']:        
        golden_set = list(ast.literal_eval(convert_string_to_set(golden_answer)))
        try:
            answer_set = list(parse_literal_with_names(convert_string_to_set(generated_answer)))
            label = set_score(golden_set, answer_set)
            return generated_answer, golden_answer, label
        except:
            print(f'Set conversion errors {generated_answer}, {golden_answer}')
            label = False
            return generated_answer, golden_answer, label
    
    # set with verifier
    elif task in ['dominating_set', 'maximal_independent_set', 'shortest_path']:
        graph = extract_graph(info)
        golden_set = list(ast.literal_eval(convert_string_to_set(golden_answer)))
        try:
            answer_set = list(parse_literal_with_names(convert_string_to_set(generated_answer)))
        except:
            print(f'Set conversion errors {generated_answer}, {golden_answer}')
            label = False
            return generated_answer, golden_answer, label
        
        answer_set = mapping_names_to_node_list(answer_set, info)
        if not answer_set:
            print(f"Convert to node id list erros {generated_answer}, {golden_answer}")
            label = False
            return generated_answer, golden_answer, label
        
        try:
            if task == 'dominating_set':
                label = is_valid_dominating_set(graph, answer_set)

            elif task == 'maximal_independent_set':
                label = is_maximal_independent_set(graph, answer_set)

            elif task == 'shortest_path':
                source, target = ast.literal_eval(info['samples'])
                label = is_valid_shortest_path(graph, answer_set, source, target, shortest_length=None)
                
            return generated_answer, golden_answer, label
        except Exception as e:
                print(f"Node reward fn errors: {golden_set}, {answer_set}, {task}, {question}")
                import traceback
                traceback.print_exc()
                print(f"Error {type(e).__name__}")
                return generated_answer, golden_answer, label
            

    # pair set with verifier
    elif task in ['max_weight_matching', 'bipartite_matching']:
        graph = extract_graph(info)
        golden_set = list(ast.literal_eval(golden_answer))
        try:
            answer_set = list(parse_literal_with_names(generated_answer))
        except:
            print(f'Set conversion errors {generated_answer}, {golden_answer}')
            label = False
            return generated_answer, golden_answer, label

        answer_set = mapping_names_to_edge_list(answer_set, info)
        if not answer_set:
            print(f"Convert to node id list erros {generated_answer}, {golden_answer}")
            label = False
            return generated_answer, golden_answer, label
        
        try:
            if task == 'max_weight_matching':
                label = is_maximal_weight_matching(graph, answer_set)

            elif task == 'bipartite_matching':
                label = is_bipartite_maximum_matching(graph, answer_set)
            
            return generated_answer, golden_answer, label
        except Exception as e:
            print(f"Edge reward fn errors: {golden_set}, {answer_set}, {graph.nodes}, {graph.edges}, {task}, {question}")
            print(info)

            import traceback
            traceback.print_exc()
            print(f"Error {type(e).__name__}")
            return generated_answer, golden_answer, label
        
    else:
        raise NotImplementedError


def compute_score(solution_str, ground_truth, extra_info) -> float:
    retval = 0.
    generated_answer = extract_answer(solution_str)
    golden_answer = strip_string(str(ground_truth))

    generated_answer, golden_answer, label = equal_function(extra_info['question'], generated_answer, golden_answer, extra_info)

    retval = float(label)
    return retval
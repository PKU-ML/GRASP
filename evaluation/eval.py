import argparse
import sys
import json
import os
import re

from datasets import load_dataset

from tool_registry import ToolRegistry
from tool_parser import ToolCallParser
from llm_engine import VLLMWrapper


def get_instructions(dataset_name: str):
    if dataset_name in ["cora", "arxiv", "pubmed"]:
        return (
            "You can view the paper as a node in a co-citation graph, where the connected nodes have citation relationships.\n"
            "If you are not sure about the category of the paper, you can query the information of its k-hop connected papers, which may help you to make a better decision.\n"
        )
    elif dataset_name == "wikics":
        return (
            "You can view the entry as a node in a Wikipedia graph, where the edges represent two terms that have hyperlinks.\n"
            "If you are not sure about the category of the entry, you can query the information of its k-hop connected entries, which may help you to make a better decision.\n"
        )
    elif dataset_name == "products":
        return (
            "You can view the product as a node in a co-purchase network from the Amazon platform, where edges represent two products that are co-purchased together.\n"
            "If you are not sure about the category of the product, you can query the information of its k-hop connected products, which may help you to make a better decision.\n"
        )
    elif dataset_name == "fb15k237":
        return (
            "You can view the entity as a node in a Freebase graph, where the edges represent two entities that have a relationship.\n"
            "If you are not sure about the category of the relationship, you can query the information of a node's k-hop connected entities, which may help you to make a better decision.\n"
        )
    elif dataset_name == "wn18rr":
        return (
            "You can view the word as a node in a WordNet graph, where the edges represent two entities that have a relationship.\n"
            "If you are not sure about the category of the relationship, you can query the information of a node's k-hop connected words, which may help you to make a better decision.\n"
        )
    elif dataset_name == "ml1m":
        return (
            "You can view the user or movie as a node in a recommendation graph from a movie rating platform., where the edges represent the rating a user gives to a movie.\n"
            "If you are not sure about the rating, you can query the information of the node's k-hop connected nodes, which may help you to make a better decision.\n"
        )
    elif dataset_name in ["explain_graphs", "scene_graphs"]:
        return ""
    elif dataset_name in ["erdos", "real_erdos"]:
        return "If necessary, you can provide Python code as a string argument to the code execution tool.\n"
    else:
        raise ValueError(f"Unsupported dataset name: {dataset_name}")


def run_agent(
    initial_prompt: str,
    llm: VLLMWrapper,
    registry: ToolRegistry,
    parser: ToolCallParser,
    max_steps: int = 10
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


def main():
    parser = argparse.ArgumentParser(description="vLLM Tool Agent Demo")
    parser.add_argument('--dataset', type=str, default="GRASP")
    parser.add_argument('--save_name', type=str, required=True)
    parser.add_argument("--model", type=str, default="models/Qwen3-4B-Thinking-2507", help="Path or HF name of the model")
    parser.add_argument("--config", type=str, default="toolconfig.json", help="Path to tool config")
    parser.add_argument("--limit", type=int, default=None, help="Limit the number of samples to test (None for all)")
    parser.add_argument("--gpu", type=int, default=8, help="vLLM parallel size，defaulting to 1",)
    
    args = parser.parse_args()

    # 使用用户指定的GPU数量
    tensor_parallel_size = max(1, args.gpu)

    print(f"🧮 vLLM tensor_parallel_size = {tensor_parallel_size}")

    # Load dataset
    dataset = load_dataset(f"datasets/{args.dataset}")
    dataset = dataset["test"]
    
    output_path = f"eval_results/{args.dataset}"
    os.makedirs(output_path, exist_ok=True)
    
    num_samples = len(dataset)
    if args.limit is not None:
        num_samples = min(args.limit, num_samples)

    try:
        registry = ToolRegistry(args.config)
        tool_parser = ToolCallParser(registry.schemas)
        
        max_tokens = 8192
        llm = VLLMWrapper(
            model_path=args.model,
            max_tokens=max_tokens,
            tensor_parallel_size=tensor_parallel_size,
        )
        
        print(f"\n📊 Dataset loaded: {len(dataset)} total samples")
        print(f"🔢 Will test {num_samples} samples\n")
        
                
        results = []
        save_name = f"{output_path}/{args.save_name}.json"
        if os.path.exists(save_name):
            with open(save_name , 'r', encoding='utf-8') as f:
                results = json.load(f)
        existing_size = len(results)
        print(f"There is already {existing_size} results, starting from {existing_size}")

        for idx in range(num_samples):
            if idx <= existing_size - 1:
                continue
            data = dataset[idx]
            prompt = data["prompt"]
            dataset_name = data["dataset_name"]

            instruction = get_instructions(dataset_name=dataset_name)
            
            assistant_outputs, tool_results, result = run_agent(prompt, llm, registry, tool_parser)
            
            if dataset_name == "erdos":
                sample_result = {
                    "index": idx,
                    "dataset_name": dataset_name,
                    "task": data["task"],
                    "prompt": prompt + "\n" + instruction,
                    "assistant_outputs": assistant_outputs,
                    "tool_results": tool_results, 
                    "result": result, # generation
                    "answer": data["answer"], # ground truth
                    "task": data["task"],
                    "nodes": data["nodes"],
                    "edges": data["edges"],
                    "directions": data["direction"],
                    "answer_types": data["answer_type"],
                    "samples": data["samples"]
                }
            elif dataset_name == "real_erdos":
                sample_result = {
                    "index": idx,
                    "dataset_name": dataset_name,
                    "task": data["task"],
                    "prompt": prompt + "\n" + instruction,
                    "assistant_outputs": assistant_outputs,
                    "tool_results": tool_results, 
                    "result": result, # generation
                    "answer": data["answer"], # ground truth
                    "task": data["task"],
                    "nodes": data["nodes"],
                    "edges": data["edges"],
                    "directions": data["direction"],
                    "answer_types": data["answer_type"],
                    "samples": data["samples"],
                    "name_to_id_mapping": data["name_to_id_mapping"]
                }
                
            else:
                sample_result = {
                    "index": idx,
                    "task": data["task"],
                    "dataset_name": dataset_name,
                    "prompt": prompt,
                    "assistant_outputs": assistant_outputs,
                    "tool_results": tool_results,
                    "result": result,
                    "answer": data["answer"]
                }
            results.append(sample_result)
            print(f"✅ Sample {idx + 1} completed successfully\n")
            
            with open(save_name , 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)


        print(f"\n💾 结果已保存到: {save_name}")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()

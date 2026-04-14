import argparse
import sys
import json
import os
import re

from datasets import load_dataset

from tool_registry import ToolRegistry
from tool_parser import ToolCallParser
from llm_engine import VLLMWrapper


SYSTEM_INSTRUCTION = """You are a helpful AI assistant capable of using various tools.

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


def run_agent(
    initial_prompt: str,
    llm: VLLMWrapper,
    registry: ToolRegistry,
    parser: ToolCallParser,
    max_steps: int = 10
):
    system_instruction = SYSTEM_INSTRUCTION + registry.get_system_prompt_snippet()
    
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
    parser.add_argument("--model", type=str, default="our_models/GRASP-4B", help="Path or HF name of the model")
    parser.add_argument("--config", type=str, default="toolconfig.json", help="Path to tool config")
    parser.add_argument("--gpu", type=int, default=2, help="vLLM parallel size，defaulting to 1",)
    args = parser.parse_args()

    tensor_parallel_size = max(1, args.gpu)
    print(f"🧮 vLLM tensor_parallel_size = {tensor_parallel_size}")
    
    
    registry = ToolRegistry(args.config)
    tool_parser = ToolCallParser(registry.schemas)

    max_tokens = 8192
    llm = VLLMWrapper(
        model_path=args.model,
        max_tokens=max_tokens,
        tensor_parallel_size=tensor_parallel_size,
    )

    prompt = "A wireless network has nodes Base_Station_1, Transmitter_1, Cell_A, Channel_A, Transceiver_A, Frequency_A, Signal_A, Station_X, Band_A, Spectrum_1, Sector_1, Relay_1, Antenna_A, Tower_1 with interference Base_Station_1 creates conflict with Transmitter_1. Base_Station_1 and Cell_A cannot operate simultaneously. Base_Station_1 conflicts with Channel_A. Base_Station_1 conflicts with Station_X. Base_Station_1 creates conflict with Band_A. Base_Station_1 and Spectrum_1 cannot operate simultaneously. Base_Station_1 creates conflict with Relay_1. Base_Station_1 and Antenna_A cannot operate simultaneously. Base_Station_1 interferes with Tower_1. Transmitter_1 interferes with Transceiver_A. Transmitter_1 creates conflict with Frequency_A. Transmitter_1 interferes with Signal_A. There is interference between Transmitter_1 and Spectrum_1. Cell_A creates conflict with Channel_A. Cell_A creates conflict with Transceiver_A. There is interference between Cell_A and Frequency_A. There is interference between Cell_A and Signal_A. Cell_A and Station_X cannot operate simultaneously. Transceiver_A interferes with Relay_1. There is interference between Signal_A and Band_A. Signal_A interferes with Sector_1. Station_X conflicts with Tower_1. There is interference between Band_A and Antenna_A. Spectrum_1 interferes with Sector_1.. Find maximal independent set.\n\nQuestion: What is a maximal independent set of this graph?\n\nYou need to format your answer as a list of node names, e.g., [node-1, node-2, ..., node-n].\n\nYou need to format your answer as a list of node names, e.g., [node-1, node-2, ..., node-n].\nIf necessary, you can provide Python code as a string argument to the code execution tool.\n"
    
    assistant_outputs, tool_results, result = run_agent(prompt, llm, registry, tool_parser)
    
    for i, assistant_output in enumerate(assistant_outputs):
        print("=" * 10 + f" assistant outputs {i+1} " + "=" * 10)
        print()

    print("=" * 10 + " tool results " + "=" * 10)
    print(tool_results)


if __name__ == "__main__":
    main()

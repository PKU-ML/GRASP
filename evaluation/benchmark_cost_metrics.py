"""
Measure runtime, token usage, tool-call overhead for tool-augmented vs no-tool inference.

Example (from repo root, after placing GRASP/cora_test.parquet under ./GRASP):
  cd evaluation && python benchmark_cost_metrics.py \\
    --parquet ../GRASP/cora_test.parquet --limit 5 --model models/Qwen3-4B-Thinking-2507
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from typing import Any

# evaluation/ as cwd when run as: python benchmark_cost_metrics.py
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from tool_parser import ToolCallParser
from tool_registry import ToolRegistry
from llm_engine import VLLMWrapper


# Match main_no_tool.TEXT_PROMPT for a fair single-turn baseline.
TEXT_PROMPT_NO_TOOL = """
Solve the above problem efficiently and clearly. The last line of your response should be of the following format:
'Therefore, the final answer is: <answer>{{ANSWER}}</answer>.' (without quotes), where ANSWER is the final chosen category.
Think step by step before answering.
"""


def _load_parquet(path: str):
    from datasets import load_dataset

    if not os.path.isfile(path):
        raise FileNotFoundError(f"Parquet not found: {path}")
    ds = load_dataset("parquet", data_files=path, split="train")
    return ds


def run_agent_with_metrics(
    initial_prompt: str,
    llm: VLLMWrapper,
    registry: ToolRegistry,
    parser: ToolCallParser,
    max_steps: int = 10,
) -> dict[str, Any]:
    """Same control flow as main.run_agent, with per-step LLM + tool timing and token counts."""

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
    {"name": "execute_code", "arguments": {"code_string": "x=3\\ny=12\\nresult=x+y\\n"}}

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
        {"role": "user", "content": initial_prompt},
    ]

    think_pattern = r"<think>(.*?)</think>"
    tool_call_pattern = r"<tool_call>(.*?)</tool_call>"
    answer_pattern = r"<answer>(.*?)</answer>"

    assistant_outputs: list[str] = []
    tool_results: list[str] = []
    steps: list[dict[str, Any]] = []

    llm_time_total = 0.0
    tool_time_total = 0.0
    prompt_tokens_total = 0
    completion_tokens_total = 0

    t_wall0 = time.perf_counter()
    final_payload: str | None = None
    status = "max_steps"

    for step in range(max_steps):
        t0 = time.perf_counter()
        assistant_output, m = llm.generate_with_metrics(messages)
        llm_dt = time.perf_counter() - t0
        llm_time_total += llm_dt
        prompt_tokens_total += m["prompt_tokens"]
        completion_tokens_total += m["completion_tokens"]

        messages.append({"role": "assistant", "content": assistant_output})
        assistant_outputs.append(assistant_output)

        steps.append(
            {
                "step": step,
                "llm_seconds": llm_dt,
                "prompt_tokens": m["prompt_tokens"],
                "completion_tokens": m["completion_tokens"],
            }
        )

        tool_call_content = re.search(tool_call_pattern, assistant_output, re.DOTALL)
        tool_call_content = tool_call_content.group(1) if tool_call_content else None
        if tool_call_content:
            success, tool_call = parser.parse(tool_call_content)
            if success:
                t1 = time.perf_counter()
                try:
                    tool_result = registry.call(tool_call)
                except Exception as e:
                    final_payload = f"Tool Error - {e}"
                    status = "tool_error"
                    break
                tool_dt = time.perf_counter() - t1
                tool_time_total += tool_dt
                steps[-1]["tool_seconds"] = tool_dt
                steps[-1]["tool_name"] = tool_call.get("name")

                truncated_result = llm.truncate_tool_result(tool_result, messages)
                truncated_result = "<tool_response>" + truncated_result + "</tool_response>"
                tool_results.append(truncated_result)

                messages.append(
                    {
                        "role": "tool",
                        "name": tool_call["name"],
                        "content": truncated_result,
                    }
                )
        else:
            answer_content = re.search(answer_pattern, assistant_output, re.DOTALL)
            answer_content = answer_content.group(1) if answer_content else None
            if answer_content:
                final_payload = assistant_output
                status = "answered"
                break
            think_content = re.search(think_pattern, assistant_output, re.DOTALL)
            think_content = think_content.group(1) if think_content else None
            if not think_content:
                final_payload = assistant_output
                status = "no_think_exit"
                break

    wall_seconds = time.perf_counter() - t_wall0
    if status == "max_steps":
        final_payload = messages[-1]["content"]

    return {
        "assistant_outputs": assistant_outputs,
        "tool_results": tool_results,
        "result": final_payload,
        "status": status,
        "wall_seconds": wall_seconds,
        "llm_seconds": llm_time_total,
        "tool_seconds": tool_time_total,
        "prompt_tokens": prompt_tokens_total,
        "completion_tokens": completion_tokens_total,
        "total_tokens": prompt_tokens_total + completion_tokens_total,
        "num_llm_calls": len(assistant_outputs),
        "num_tool_calls": len(tool_results),
        "steps": steps,
    }


def run_no_tool_single_turn(llm: VLLMWrapper, user_prompt: str) -> dict[str, Any]:
    """One chat turn, same style as main_no_tool (user message only, no tools)."""
    full_user = user_prompt + TEXT_PROMPT_NO_TOOL
    messages = [{"role": "user", "content": full_user}]
    t0 = time.perf_counter()
    text, m = llm.generate_with_metrics(messages)
    wall = time.perf_counter() - t0
    return {
        "text": text,
        "wall_seconds": wall,
        "llm_seconds": wall,
        "prompt_tokens": m["prompt_tokens"],
        "completion_tokens": m["completion_tokens"],
        "total_tokens": m["prompt_tokens"] + m["completion_tokens"],
        "num_llm_calls": 1,
        "num_tool_calls": 0,
    }


def _aggregate(samples: list[dict]) -> dict[str, Any]:
    n = len(samples)
    if n == 0:
        return {}

    def _sum(k: str) -> float:
        return float(sum(s.get(k, 0) for s in samples))

    wall = _sum("wall_seconds")
    llm = _sum("llm_seconds")
    tool = _sum("tool_seconds")
    pt = _sum("prompt_tokens")
    ct = _sum("completion_tokens")
    tot = _sum("total_tokens")
    n_tools = sum(s.get("num_tool_calls", 0) for s in samples)
    n_llm = sum(s.get("num_llm_calls", 0) for s in samples)

    return {
        "num_samples": n,
        "wall_time_sec_total": wall,
        "wall_time_sec_mean": wall / n,
        "llm_time_sec_total": llm,
        "llm_time_sec_mean": llm / n,
        "tool_time_sec_total": tool,
        "tool_time_sec_mean": tool / n,
        "tool_time_fraction_of_wall": (tool / wall) if wall > 0 else 0.0,
        "prompt_tokens_total": int(pt),
        "completion_tokens_total": int(ct),
        "total_tokens": int(tot),
        "mean_total_tokens_per_sample": tot / n,
        "mean_prompt_tokens_per_sample": pt / n,
        "mean_completion_tokens_per_sample": ct / n,
        "total_tool_calls": int(n_tools),
        "mean_tool_calls_per_sample": n_tools / n,
        "total_llm_forward_calls": int(n_llm),
        "mean_llm_forward_calls_per_sample": n_llm / n,
    }


def main():
    p = argparse.ArgumentParser(description="Benchmark cost metrics: tool vs no-tool")
    p.add_argument("--subtask", type=str, default="cora", help="Used with --data_root")
    p.add_argument("--model", type=str, default="models/Qwen3-4B-Thinking-2507")
    p.add_argument("--config", type=str, default="toolconfig.json")
    p.add_argument("--limit", type=int, default=10, help="Max samples (default 10 for smoke test)")
    p.add_argument("--gpu", type=int, default=1, help="tensor_parallel_size")
    p.add_argument("--max_steps", type=int, default=10)
    p.add_argument("--skip_no_tool", action="store_true", help="Only run tool-augmented path")
    p.add_argument("--skip_tool", action="store_true", help="Only run no-tool baseline")
    p.add_argument("--out", type=str, default=None, help="Write JSON report path")
    args = p.parse_args()
    
    parquet_path = f"datasets/GRASP/{args.subtask}_test.parquet"

    dataset = _load_parquet(parquet_path)
    n = len(dataset)
    limit = min(args.limit, n) if args.limit else n

    registry = ToolRegistry(args.config)
    tool_parser = ToolCallParser(registry.schemas)
    max_tokens = 8192
    llm = VLLMWrapper(
        model_path=args.model,
        max_tokens=max_tokens,
        tensor_parallel_size=max(1, args.gpu),
    )

    tool_samples: list[dict[str, Any]] = []
    no_tool_samples: list[dict[str, Any]] = []

    for idx in range(limit):
        row = dataset[idx]
        prompt = row["prompt"]
        dataset_name = row["dataset_name"]
        # Match evaluation/main.py: run_agent(prompt) only (instruction is not prepended).

        if not args.skip_tool:
            r = run_agent_with_metrics(
                prompt,
                llm,
                registry,
                tool_parser,
                max_steps=args.max_steps,
            )
            r["index"] = idx
            r["dataset_name"] = dataset_name
            tool_samples.append(r)

        if not args.skip_no_tool:
            # Baseline: same underlying task prompt as in main_no_tool (TEXT appended only)
            r0 = run_no_tool_single_turn(llm, prompt)
            r0["index"] = idx
            r0["dataset_name"] = dataset_name
            no_tool_samples.append(r0)

        print(f"Done sample {idx + 1}/{limit}")

    agg_tool = _aggregate(tool_samples) if tool_samples else {}
    agg_no = _aggregate(no_tool_samples) if no_tool_samples else {}

    comparison: dict[str, Any] = {}
    if agg_tool and agg_no:
        tt_t = agg_tool["mean_total_tokens_per_sample"]
        tt_n = agg_no["mean_total_tokens_per_sample"]
        wt_t = agg_tool["wall_time_sec_mean"]
        wt_n = agg_no["wall_time_sec_mean"]
        comparison = {
            "mean_total_tokens_ratio_tool_over_no_tool": (tt_t / tt_n) if tt_n > 0 else None,
            "mean_wall_time_sec_ratio_tool_over_no_tool": (wt_t / wt_n) if wt_n > 0 else None,
            "extra_mean_tokens_per_sample_vs_no_tool": tt_t - tt_n,
            "tool_overhead_mean_seconds_per_sample": agg_tool.get("tool_time_sec_mean", 0),
            "tool_overhead_fraction_of_wall_tool": agg_tool.get("tool_time_fraction_of_wall", 0),
        }

    rl_notes = {
        "inference": (
            "Report mean_total_tokens_per_sample and mean_llm_forward_calls_per_sample for tool runs; "
            "compare to no-tool single-turn totals for the same prompts."
        ),
        "rl_training_cost_proxy": (
            "Rollout cost in RL is dominated by policy forward passes × tokens per pass (plus ref/critic if used). "
            "Multi-turn + tools increases tokens per rollout and number of forward calls per episode. "
            "Typical reporting: (tokens per rollout) × (rollouts per step) × (optimization steps), "
            "using trainer logs for exact GPU-hours."
        ),
        "two_stage_rl": (
            "If stage 1 and stage 2 differ in max steps or tool usage, repeat this benchmark per stage config "
            "or aggregate from logged trajectories."
        ),
    }

    report = {
        "parquet": parquet_path,
        "model": args.model,
        "limit": limit,
        "max_steps_tool": args.max_steps,
        "with_tool": {"per_sample": tool_samples, "aggregate": agg_tool},
        "no_tool": {"per_sample": no_tool_samples, "aggregate": agg_no},
        "comparison": comparison,
        "rl_training_notes": rl_notes,
    }

    out_path = args.out
    if out_path is None:
        out_path = os.path.join(_HERE, f"cost_metrics_report_{args.subtask}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n=== Aggregate (with tools) ===")
    print(json.dumps(agg_tool, indent=2, ensure_ascii=False))
    print("\n=== Aggregate (no tools) ===")
    print(json.dumps(agg_no, indent=2, ensure_ascii=False))
    print("\n=== Comparison ===")
    print(json.dumps(comparison, indent=2, ensure_ascii=False))
    print(f"\nFull report written to: {out_path}")


if __name__ == "__main__":
    main()

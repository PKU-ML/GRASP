import json
from pathlib import Path

def aggregate_no_tool(json_path: str):
    rows = json.loads(Path(json_path).read_text(encoding="utf-8"))
    cms = [
        r["cost_metrics_no_tool"]
        for r in rows
        if isinstance(r, dict) and isinstance(r.get("cost_metrics_no_tool"), dict)
    ]
    n = len(cms)
    if n == 0:
        return {}

    def s(k: str) -> float:
        return float(sum(cm.get(k, 0) for cm in cms))

    wall = s("wall_seconds")
    llm = s("llm_seconds")
    pt = s("prompt_tokens")
    ct = s("completion_tokens")
    tot = s("total_tokens")
    n_llm = sum(int(cm.get("num_llm_calls", 0)) for cm in cms)

    return {
        "num_samples": n,
        "wall_time_sec_total": wall,
        "wall_time_sec_mean": wall / n,
        "llm_time_sec_total": llm,
        "llm_time_sec_mean": llm / n,
        "prompt_tokens_total": int(pt),
        "completion_tokens_total": int(ct),
        "total_tokens": int(tot),
        "mean_total_tokens_per_sample": tot / n,
        "mean_prompt_tokens_per_sample": pt / n,
        "mean_completion_tokens_per_sample": ct / n,
        "total_llm_forward_calls": int(n_llm),
        "mean_llm_forward_calls_per_sample": n_llm / n,
    }

if __name__ == "__main__":
    path = "eval_results/GRASP_cost_no_tool/erdos/Qwen3-4B-Thinking-2507.json"
    print(path)
    agg = aggregate_no_tool(path)
    print("=== Aggregate cost metrics (no tool) ===")
    print(json.dumps(agg, indent=2, ensure_ascii=False))
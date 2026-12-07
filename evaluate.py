import json
import time
from query import retrieve_hybrid_sync, ask_sync

def run_eval():
    with open("sample_eval_set.json", "r") as f:
        eval_set = json.load(f)
    
    modes = ["dense", "hybrid", "rerank"]
    results = {}

    for mode in modes:
        hits = 0
        refusal_correct = 0
        total_answerable = 0
        total_unanswerable = 0
        latencies = []
        
        print(f"\nEvaluating Mode: {mode.upper()}")
        for item in eval_set:
            is_answerable = item["ground_truth_source"] is not None
            if is_answerable:
                total_answerable += 1
            else:
                total_unanswerable += 1

            chunks, metrics = retrieve_hybrid_sync(item["question"], mode=mode)
            
            if is_answerable:
                retrieved_pairs = [(c["source"], c["page"]) for c in chunks]
                if (item["ground_truth_source"], item["ground_truth_page"]) in retrieved_pairs:
                    hits += 1
                    
            # --- Add sleep to respect API rate limits ---
            time.sleep(4.5) 
            
            try:
                answer_text, _, _ = ask_sync(item["question"], mode=mode)
            except Exception as e:
                print(f"  [API Error] {e}")
                answer_text = "Error"

            if not is_answerable:
                if "Not covered" in answer_text:
                    refusal_correct += 1
                    print(f"  [Refusal Correct] Q: {item['question'][:30]}...")
                else:
                    print(f"  [Hallucinated!] Q: {item['question'][:30]}...")

            latencies.append(metrics["retrieval_ms"] + metrics["rerank_ms"])
            
        hit_rate = (hits / total_answerable) * 100 if total_answerable else 0
        refusal_rate = (refusal_correct / total_unanswerable) * 100 if total_unanswerable else 0
        avg_latency = sum(latencies) / len(latencies) if latencies else 0
        
        results[mode] = {
            "hit_rate": hit_rate, 
            "refusal_rate": refusal_rate, 
            "latency": avg_latency
        }
        
    print("\n--- FINAL ABLATION TABLE ---")
    print("| Mode | Hit Rate@5 | Refusal Accuracy | Avg Latency |")
    print("| :--- | :--- | :--- | :--- |")
    for mode in modes:
        r = results[mode]
        print(f"| {mode.capitalize()} | {r['hit_rate']:.1f}% | {r['refusal_rate']:.1f}% | {r['latency']:.0f} ms |")

if __name__ == "__main__":
    run_eval()
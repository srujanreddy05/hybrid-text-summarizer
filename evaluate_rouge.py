import time
from datasets import load_dataset
from rouge_score import rouge_scorer
from summarizer import extractive_summarize, abstractive_summarize

print("Streaming 25 test articles from CNN/DailyMail...")
dataset = load_dataset("abisee/cnn_dailymail", "3.0.0", split="test", streaming=True)
samples = list(dataset.take(25))

scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

results = {
    "extractive": {"rouge1": [], "rouge2": [], "rougeL": [], "time": []},
    "abstractive": {"rouge1": [], "rouge2": [], "rougeL": [], "time": []},
}

for i, item in enumerate(samples, 1):
    article = item["article"]
    reference = item["highlights"]

    t0 = time.perf_counter()
    ext_sum = extractive_summarize(article, sentence_count=3)
    results["extractive"]["time"].append(time.perf_counter() - t0)
    ext_scores = scorer.score(reference, ext_sum)
    for k in ("rouge1", "rouge2", "rougeL"):
        results["extractive"][k].append(ext_scores[k].fmeasure)

    t0 = time.perf_counter()
    abs_sum = abstractive_summarize(article, max_length=130, min_length=30)
    results["abstractive"]["time"].append(time.perf_counter() - t0)
    abs_scores = scorer.score(reference, abs_sum)
    for k in ("rouge1", "rouge2", "rougeL"):
        results["abstractive"][k].append(abs_scores[k].fmeasure)

    print(f"Evaluated {i}/25 articles...")

print("\n=== BENCHMARK RESULTS (25 CNN/DailyMail Test Articles) ===")
for mode in ("extractive", "abstractive"):
    r1 = sum(results[mode]["rouge1"]) / len(samples)
    r2 = sum(results[mode]["rouge2"]) / len(samples)
    rl = sum(results[mode]["rougeL"]) / len(samples)
    avg_t = sum(results[mode]["time"]) / len(samples)
    print(f"{mode.upper():12} | ROUGE-1: {r1:.4f} | ROUGE-2: {r2:.4f} | ROUGE-L: {rl:.4f} | Avg Latency: {avg_t:.2f}s")

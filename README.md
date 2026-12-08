# Hybrid AI Text Summarizer

An NLP web application and REST API supporting raw text, live webpage URL scraping, and multi-page PDF summarization using **Abstractive (DistilBART)** and **Extractive (TextRank)** engines.

## Benchmark Results (25 CNN/DailyMail Test Articles)
| Mode | Engine | ROUGE-1 | ROUGE-2 | ROUGE-L | Avg CPU Latency |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Extractive** | TextRank (`sumy`) | 0.2279 | 0.0596 | 0.1523 | **0.09s** |
| **Abstractive** | `distilbart-cnn-12-6` | **0.3526** | **0.1476** | **0.2670** | 8.32s |

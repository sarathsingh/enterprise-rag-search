# How each number was measured

The [README](../README.md) tells the story. This page has the evidence behind it. Raw results are in [results/](results/). Every number here can be reproduced with the script named beside it.

## How the tests work

- 28 documents, 3,831 pages, and 711 questions written about them. People marked which pages answer each question.
- 370 questions were used to choose the design. The other 341 were kept aside and used once, for the final numbers.
- A stronger model graded the answers. It saw the reference answer, up to four of the marked pages and the passages the reply cited. A review of 14 sampled grades found no disagreement, but at least one lenient grade turned up elsewhere, so treat the scores as close, not exact.
- An earlier grader saw only the reference answers. I replaced it because some references are wrong or incomplete, and it marked good answers as wrong. The new grader was applied to every design.
- "Likely range" below is a 95% range from resampling the same questions.

## Search quality at each step

`scripts/evaluate_search.py --split final`, 341 questions, no permission filter.

| Design | Right page in top 5 | Ranking score (nDCG@10) | Typical time |
|---|---|---|---|
| Basic RAG | 79% | 0.531 | 0.02 s |
| + layout-aware reading | 82% | 0.542 | 0.02 s |
| + keyword search | 85% | 0.574 | 0.02 s |
| + pictures described | 85% | 0.576 | 0.02 s |
| + small local reranker | 85% | 0.581 | 1.48 s |
| + LLM reranker instead | **91%** | **0.691** | 2.51 s |

Only keyword search and the LLM reranker made a difference larger than chance. Times exclude turning the question into a vector, which adds about 0.4 s.

## Does better document reading help the answers?

`scripts/evaluate_answers.py --split tune --limit 185`, chosen design with parts removed.

| Document reading | Correct answers |
|---|---|
| Plain text only | 69% |
| + layout and tables | 78% |
| + pictures described | 76% |

- Layout reading helps: 9 points better, likely range 3 to 15. The gain shows up in the answers more than in the search scores, because the model can read a table that kept its columns.
- It also explains most of the unmatched quotes. With plain text, 25 of 185 answers had a quote that could not be found on the page. With layout reading it was 3. The quote check itself is in every version, including the first.
- Describing pictures made no measurable difference: 2 points lower, likely range 8 lower to 4 higher.

## Meaning, keywords or both

`scripts/evaluate_search.py --only codes`, 38 codes from the manuals and 370 ordinary questions.

| Search | Codes in top 5 | Right page in top 5 | Ranking score (nDCG@10) |
|---|---|---|---|
| Meaning only | 8 of 38 | 80% | 0.544 |
| Keywords only | 36 of 38 | 79% | 0.498 |
| **Both, merged** | 35 of 38 | 82% | 0.567 |

## Permissions

`scripts/evaluate_access.py`. Four analysts each ask 249 finance questions, and each may read one bank's report.

| Check | Searches showing a forbidden file | Searches left empty |
|---|---|---|
| None | 853 of 996 | 0 |
| After the search | 0 | 622 of 996 |
| **Inside the search** | 0 | 0 |

In a separate run of whole answers, 80 questions were asked by people without access to the marked pages. No reply cited a file they could not open. 73 said the answer was not found; the rest answered from files the person could open.

## Embedding model and size

`scripts/evaluate_search.py --only embeddings`, 370 questions, meaning search only.

| Model | Right page in top 5 | Vectors in memory |
|---|---|---|
| OpenAI small, 1,536 numbers | 81% | 102 MB |
| **OpenAI small, 512 numbers** | 80% | 34 MB |
| OpenAI small, 256 numbers | 78% | 17 MB |
| bge-small, runs locally, 384 numbers | 77% | 25 MB |

## Similar-question cache

`scripts/evaluate_semantic_cache.py`, 20 hand-written pairs of questions.

| Similarity needed | Right answer reused | Wrong answer served |
|---|---|---|
| 0.80 | 9 of 10 | 8 of 10 |
| 0.85 | 8 of 10 | 6 of 10 |
| 0.90 | 1 of 10 | 5 of 10 |
| 0.95 | 0 of 10 | 3 of 10 |

"Net income in 2024" and "net income in 2023" look more alike to the model than most rewordings of one question do.

## Speed and size

`scripts/evaluate_scale.py`, 16 people searching at once, Qdrant on one laptop. The extra passages are slightly altered copies of real ones.

| Passages | Method | 95% faster than | Searches per second | Best matches found |
|---|---|---|---|---|
| 100,000 | Compare with everything | 132 ms | 203 | 100% |
| 100,000 | HNSW index, `ef` 128 | 34 ms | 950 | 100% |
| 1,000,000 | Compare with everything | 978 ms | 22 | 100% |
| 1,000,000 | HNSW index, `ef` 32 | 35 ms | 872 | 98.7% |
| 1,000,000 | **HNSW index, `ef` 128** | 51 ms | 526 | 99.9% |
| 1,000,000 | HNSW index, `ef` 256 | 81 ms | 372 | 99.9% |

`ef` is how many candidates the index considers. Above 128 it only got slower. At 10,000 passages Qdrant scans everything anyway, in about 16 ms. Building the index for 1 million passages took 8 minutes.

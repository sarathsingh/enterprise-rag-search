# Enterprise RAG search

A worked example of building retrieval-augmented generation (RAG) for a company: search the documents, give the relevant passages to a language model, and get an answer with its source.

**The customer.** An industrial group has 3,831 pages of maintenance manuals, HR reports and bank filings. Staff want to ask questions in plain English. Every answer must point to its page, and nobody may see a document they are not cleared to open.

**What happened.** The first version answered 51% of test questions correctly. I traced the failures through the pipeline and fixed the parts that caused them. The final version answers 78% correctly.

![Results of the first and final versions on 341 questions](docs/images/results.png)

| | First version | Final version |
|---|---|---|
| Typical answer time | 3.1 s | 6.1 s |
| Model cost per 1,000 questions | $0.34 | $1.09 |

*The customer is fictional. The documents, the system and the measurements are real.*

**On this page:** [Architecture](#architecture) | [One question, step by step](#one-question-step-by-step) | [Seven problems and fixes](#seven-problems-and-fixes) | [Where the time goes](#where-the-time-goes) | [How it was tested](#how-it-was-tested) | [Before a real rollout](#before-a-real-rollout) | [Run it](#run-it)

## Architecture

![Architecture of the final system](docs/images/architecture.png)

| Stage | First version | Final version |
|---|---|---|
| Read the PDF | Text layer only (PDFium) | Docling for layout and tables, plus GPT-6 Luna for scans and charts |
| Split | Every 200 words, 40 overlapping | At headings and table rows, up to about 220 words, one page each |
| Meaning search | `text-embedding-3-small`, 512 numbers, cosine similarity | The same |
| Keyword search | None | BM25 (`k1` 1.2, `b` 0.75) |
| Merge | Not needed | Reciprocal rank fusion |
| Permissions | None | Filter inside both searches |
| Rerank | None | GPT-6 Luna orders 30 passages and keeps 6 |
| Answer | GPT-6 Luna, top 5 passages | GPT-6 Luna, best 6 passages |
| Check | Code compares each quote with its source | The same |

The answering model never changed. The whole gain comes from giving it better passages.

## One question, step by step

A technician asks: **"Does the AFTF technical manual prohibit substitutions for ignition cables?"**

1. **Embed.** The question becomes a list of 512 numbers that represent its meaning.
2. **Search twice.** Qdrant returns the 50 passages closest in meaning, and the 50 with the best keyword match. Both searches skip anything the person may not read.
3. **Merge.** The two lists become one, and the top 30 are kept. The right passage, a parts table on page 25, is **7th**.
4. **Rerank.** GPT-6 Luna reads all 30 against the question. Page 25 moves to **1st**, and the best six go forward.
5. **Answer.** The model must copy its evidence before it answers: *"Connects ignition transformer to ignitor. No substitution permitted."*
6. **Check.** Code confirms that quote really is on page 25.

> **Yes.** The manual's consumables table states "No substitution permitted" for ignition cable. [page 25]

This took 5.2 seconds and used 7,808 input tokens, which costs less than a tenth of a cent.

## Seven problems and fixes

Problems 1 to 3 are about getting answers right. Problems 4 to 7 are about running safely in a company. Tables below use the questions set aside for choosing between options, so they differ slightly from the final scores above.

### 1. Tables lost their meaning when PDFs were read

**The problem.** Bank of America's efficiency ratio improved from 66.79 to 65.57 in 2024. Asked about it with plain text, the system said it could not find the answer. PDF text extraction returns words in order but drops the grid around them.

![A table row read as plain text and by the layout reader](docs/images/reading.png)

**The fix.** [Docling](https://github.com/docling-project/docling) detects headings, tables and reading order, and writes each table with its column names. Long tables are cut between rows, and the header is repeated on every piece. Pages with scans or charts also get a written description from GPT-6 Luna.

| Option | Correct answers | One-off cost |
|---|---|---|
| Plain text | 69% | None |
| **Docling layout** | **78%** | About 80 minutes on a laptop |
| Docling + picture descriptions (in use) | 76% | The same, plus $0.39 |

**Why this choice.** Reading is slow but happens once per document, and it lifts every later stage.

**The trade-off.** More processing time, and a heavier tool to maintain. Picture descriptions did not raise the score; 78% and 76% are too close to call. I kept them so scanned pages with no text can still be found, but they are the first thing I would cut.

### 2. Meaning search missed names, dates and codes

**The problem.** An embedding captures what a passage is *about*. It is weak on exact terms. For the question below, it ranked a bank's staff benefits first, and the first correct page came 34th.

![Results from meaning search, keyword search and both merged](docs/images/hybrid.png)

Codes were worse. A search for `AN-124`, an aircraft, returned captions about air force bases. Only 8 of 38 such codes were found in the top five.

**The fix.** Run a second search with **BM25**, the standard keyword-ranking formula. It scores a passage higher when it contains the question's words, when those words are rare across all documents, and when the passage is short. Codes such as `AN-124` are kept whole as well as split.

The two searches score on different scales (0.53 against 27.37), so the scores cannot be added. **Reciprocal rank fusion (RRF)** uses positions instead:

```text
score = 1 / (1 + position in meaning list) + 1 / (1 + position in keyword list)

Page 17:  34th by meaning, 2nd by keyword  =  1/35 + 1/3  =  0.36   → 3rd overall
```

Many articles use 60 where this has 1. The small number is Qdrant's default, and it trusts the top of each list more.

| Option | Codes found in top 5 | Right page in top 5, ordinary questions |
|---|---|---|
| Meaning only | 8 of 38 | 80% |
| Keywords only (BM25) | 36 of 38 | 79% |
| **Both, merged with RRF** | **35 of 38** | **82%** |

**Why this choice.** Each search fails on different questions. Together they cover both kinds, and the extra search takes milliseconds.

**The trade-off.** A second index to store. Merging can also push a good result down, which is the next problem.

### 3. The right passage was found, but the model never saw it

**The problem.** A correct page was in the top 30 results 96% of the time, but in the top 5 only 82% of the time. With five passages, the ignition cable question got this answer:

> "The manual does **not** explicitly prohibit substitutions for ignition cables."

The rule was in 7th place. The first version happened to get this one right, so better search alone had made it worse.

![How reranking changed the order of passages](docs/images/rerank.png)

**The fix.** Search compares numbers computed in advance, so it never reads the question and passage together. A **reranker** does. GPT-6 Luna gets the question and all 30 passages, and returns the numbers of the most useful ones in order. If that call fails, the system falls back to the top 15 in search order.

![Accuracy against answer time for five options](docs/images/tradeoff.png)

**Why this choice.** Accuracy matters most here: a wrong maintenance answer costs more than a short wait. Passing 12 passages instead of 6 cost more and scored the same.

**The trade-off.** 2.6 seconds and $0.57 per 1,000 questions more than passing 15 passages unranked. For a live chat I would choose the 15. I also tried a small local reranker (`ms-marco-MiniLM-L6-v2`): it is free to call, but added 1.5 seconds on this laptop with no clear gain in ranking.

### 4. Search ignored who was asking

**The problem.** Analysts who cover rival banks must not see each other's files. The first version had no check. The common fix, removing forbidden results after the search, leaves people with nothing when other teams' files fill the top places.

![Three ways to apply permissions, for one question](docs/images/permissions.png)

**The fix.** Every passage stores the groups that may read it. The filter goes inside each of the two searches, so forbidden passages never take a place in the list (simplified):

```python
client.query_points(
    "passages",
    prefetch=[
        Prefetch(query=meaning, using="meaning", filter=may_read(groups), limit=50),
        Prefetch(query=words, using="words", filter=may_read(groups), limit=50),
    ],
    query=FusionQuery(fusion=Fusion.RRF),
    limit=30,
)
```

**Why this choice.** It is the only option of the three that neither leaks nor comes back empty. A separate index per team would also work, but shared files would be stored many times.

**The trade-off.** The access list is a copy, so it must be kept in step with the source system. Once the index is told, a change takes effect in about 0.1 seconds.

### 5. Changing one line meant reloading the whole document

**The problem.** The Citigroup report is split into 4,095 passages. If one sentence changes, a simple pipeline embeds all 4,095 again.

**The fix.** Each passage's ID is a SHA-256 hash of its content and page. On update, the system compares old and new IDs, adds the new ones, then deletes the old ones. Adding first means the document never disappears from search.

| Option | Passages embedded after a one-sentence edit |
|---|---|
| Reload the document | 4,095 |
| **Compare IDs** | **1**, searchable 1.6 seconds later |

**Why this choice.** Cost follows the size of the change, not the size of the document.

**The trade-off.** The page number is part of the ID. If a new paragraph pushes text onto the next page, that text counts as changed. I accepted this because every citation must name the right page.

### 6. Reusing saved answers could serve the wrong one

**The problem.** A *semantic cache* saves money by reusing an answer when a new question is similar enough to an old one. I tested the idea before building it, and it is not safe here.

![Similarity of question pairs with the same and different answers](docs/images/cache.png)

**The fix.** An answer is reused only when the words match and the person has exactly the same access. Any change to a document or a permission clears the cache.

| Option | Right answers reused | Wrong answers served |
|---|---|---|
| Semantic, cut-off 0.80 | 9 of 10 | 8 of 10 |
| Semantic, cut-off 0.95 | 0 of 10 | 3 of 10 |
| **Same words, same access** | Only exact repeats | 0 of 10, because the words differ |

**Why this choice.** No cut-off separates the two groups, so tuning it would not help.

**The trade-off.** Fewer answers are reused, so the model bill is higher.

### 7. Search slows down as the collection grows

**The problem.** Comparing a question with every passage is exact, but the work grows with the collection.

![Search time as the collection grows, with and without an index](docs/images/scale.png)

**The fix.** **HNSW** links each passage to its near neighbours in a graph. A search walks towards the closest matches instead of checking everything. The main settings are `m` (links per passage, 16) and `ef` (candidates considered, 128 in this test).

| At 1 million passages | 95% of searches faster than | Best matches found |
|---|---|---|
| Compare with everything | 978 ms | 100% |
| HNSW, `ef` 32 | 35 ms | 98.7% |
| **HNSW, `ef` 128** | **51 ms** | **99.9%** |
| HNSW, `ef` 256 | 81 ms | 99.9% |

**Why this choice.** `ef` 128 finds almost everything. Doubling it only made search slower.

**The trade-off.** It misses 1 in 1,000 of the best matches, and the index took 8 minutes to build. At today's 16,531 passages either method is fast. The larger collections were made by altering real passages.

## Where the time goes

| Step | Typical time |
|---|---|
| Embed the question | 0.4 s |
| Search and merge | 0.01 s |
| Rerank | 2.6 s |
| Write and check the answer | 2.7 s |

Search is not the slow part. The two model calls are, so that is where any speed work should go.

## How it was tested

- **Questions.** 711 questions with marked answer pages. I used 370 to make choices and kept 341 for the final score.
- **Search** was scored by whether a marked page reached the top five.
- **Answers** were graded by a stronger model that saw the marked pages, the reference answer and the reply. It is not perfect.
- **Chance.** The 27-point gain has a likely range of 22 to 33 points.

Every table, method and margin of error is in [docs/measurements.md](docs/measurements.md). The examples come from [examples.json](docs/results/examples.json).

## Other choices

| Part | Choice | Why | What it costs |
|---|---|---|---|
| Database | Qdrant | Meaning, keywords and permissions in one query | One more service to run |
| Embedding size | 512 of 1,536 numbers | A third of the memory, 2 points fewer hits | Slightly weaker meaning search |
| Citations | Passages never cross a page | Every source is one exact page | Text that runs over a page is split |
| Framework | None | Every step is visible and testable | More code to maintain |

## Before a real rollout

- **9% of answers are still wrong.** In the ones I read, it usually missed items in a long list or said something was missing when it was there.
- **Permissions are set in code.** A real system must sync them from a source such as SharePoint, and any delay is a security gap.
- **People should check a sample of the grades,** ideally the customer's own experts.
- **It runs on one laptop.** 5% of answers take over 13 seconds, and the cache would need to be shared between servers.

## The demo

Chen covers Citigroup and Jaya covers JPMorgan. They ask the same question, and each gets an answer from their own file.

![The demo showing two people getting different answers to one question](docs/images/demo.png)

<details>
<summary><b>Terms used on this page</b></summary>

| Term | Meaning |
|---|---|
| RAG | Finding relevant text first, then asking a model to answer from it |
| Passage (chunk) | A short piece of a document, the unit that is searched |
| Embedding (vector) | A list of numbers for the meaning of a text; similar texts get similar numbers |
| Cosine similarity | How closely two embeddings point the same way; 1 is identical |
| BM25 | A keyword-ranking formula that favours rare words and short passages |
| RRF | Merging ranked lists by position instead of score |
| Hybrid search | Meaning and keyword search together |
| Reranker | A second model that reads the question and passages together and reorders them |
| HNSW | A graph index that finds close vectors without checking them all |
| Top k | How many results are kept |

</details>

## Run it

You need Python 3.12, an OpenAI or Azure OpenAI key, and [Qdrant](https://qdrant.tech/documentation/quick-start/). The download is about 700 MB.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS or Linux
pip install -e ".[parsing]"
docker run -d -p 127.0.0.1:6333:6333 qdrant/qdrant:v1.21.0
```

Copy `.env.example` to `.env`, add your key, then:

```bash
python scripts/get_data.py
python scripts/parse.py                # the slow step; safe to stop and restart
python scripts/describe_pictures.py    # about $0.40
python scripts/build.py                # about $0.10
streamlit run app.py
```

The tests need no key, database or download:

```bash
pip install -e . --group dev           # needs pip 25.1 or later
pytest
```

## About

The company, people and permissions are fictional. The documents are real and public; see [DATA.md](DATA.md) for sources and licences. This is not affiliated with any organisation named in them, and must not be used for maintenance, HR or investment decisions.

Code is under the MIT licence. Built with AI coding assistance.

# Enterprise RAG search

Ask questions across 3,831 pages of manuals, HR reports and bank filings. You get an answer with the exact page behind it, and only from files you are allowed to open.

This project starts with a basic RAG system, finds where it breaks, and fixes it one measured step at a time.

![Before and after: correct answers rose from 51% to 78%, wrong answers fell from 20% to 9%, at twice the time and three times the cost](docs/images/scorecard.png)

## Same question, different people

Chen covers Citigroup and Jaya covers JPMorgan. Neither can see the other's file, so the same question gets each of them their own answer.

![Chen asks for net income in 2024 and gets Citigroup's figure. Jaya asks the same and gets JPMorgan's](docs/images/demo.png)

## Architecture

![Architecture before and after](docs/images/architecture.png)

## What broke, and what fixed it

### 1. The right page was found, but ranked too low

A correct page was in the top 30 results 96% of the time, but in the top 5 only 82% of the time.

**Fix:** a low-cost LLM reads the top 30 and picks the best 6. If it fails, the system uses the top 15 in search order.

![Five designs compared by answer quality, time and cost](docs/images/designs.png)

**Trade-off:** about 3 more seconds per answer. If speed matters more, passing 15 passages without a reranker is the better choice. A small local reranker was also tested; it added 1.5 seconds and no clear benefit.

### 2. Exact codes were missed

Searching by meaning does not understand codes such as `AN-124` or `ACE-410`.

**Fix:** a keyword search runs beside it and the two lists are merged. Codes found in the top 5 went from **8 to 35 of 38**, with no noticeable delay.

### 3. Permissions leaked, or left people with nothing

**Fix:** the permission rule runs inside both searches, so a forbidden passage is never ranked at all.

![Leaks and empty results for three ways of checking permissions](docs/images/permissions.png)

Removing someone's access takes effect in about 0.1 seconds. When 80 questions were asked by people without access to the answer, no reply cited a file they could not open.

### 4. Tables and diagrams turned to mush

Plain text extraction loses columns, so figures end up beside the wrong labels.

**Fix:** a layout reader keeps tables and headings intact. Correct answers rose from **69% to 78%** with everything else unchanged.

**What did not help:** a vision model also describes diagrams and scans. It made no measurable difference on this test. It stays because it cost $0.39 once and some scanned pages have no other text, but it would be the first thing to cut.

### 5. A small edit meant rebuilding the document

**Fix:** each passage gets an ID made from its content, so only changed passages are touched. Editing one of 4,095 passages in a report re-embedded **1**, and the new text was searchable in 1.6 seconds.

### 6. Quotes that were not in the source

**Fix:** code checks every quote against the page and asks the model once more if one does not match. With basic RAG, 36 of 341 answers still had a quote that could not be matched. With the final design, **none** did.

### 7. Reusing answers for similar questions was unsafe

Caching answers for *similar* questions saves money, but "net income in 2024" and "net income in 2023" look almost identical to a model. At a 0.90 similarity cut-off it served a wrong answer for 5 of 10 different questions, and reused a right one for only 1 of 10.

**Fix:** an answer is reused only for the same words and the same access. Any document or permission change clears the cache.

### 8. Will it cope with more documents?

![Search time at 100,000 and 1 million passages, with and without an index](docs/images/scale.png)

The index is 19 times faster at 1 million passages and misses 0.1% of the best matches. Extra passages were made by altering real ones.

## Main decisions

| Part | Choice | Why | What it costs |
|---|---|---|---|
| Search database | Qdrant | Meaning, keywords and permissions in one query | One more service to run |
| Embeddings | OpenAI small, cut to 512 numbers | A third of the memory for 2 points fewer hits | Documents go to an API |
| Passages | One page each | Every citation points to an exact page | Text that crosses a page is split |
| PDF reader | Docling, run locally | Keeps tables, no charge per page | About 80 minutes on a laptop |
| Answers | GPT-6 Luna, low effort | About $1 per 1,000 questions | Weaker on questions needing many pages |
| Framework | None | Every step is visible and testable | More code to maintain |

## Known limits

- **9% of answers are still wrong.** The usual causes are lists spread over many pages, and saying something is missing when it is there.
- Answers were graded by a stronger model, not by people. The grades are not perfect.
- Permissions are fictional and set in code. A real system would sync them from a source such as SharePoint, and that delay is not tested here.
- The cache and spending totals live in memory, on one machine.
- Speeds are from one laptop. Answers take about 6 seconds, and 5% take over 13.

Both designs use the same answer step, so the gain comes from reading and search. More detail: [experiments](docs/experiments.md).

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

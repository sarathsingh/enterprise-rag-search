# Enterprise RAG search

An industrial group wants one place to ask questions across its maintenance manuals, HR reports and bank filings: 3,831 pages of text, tables, scans and diagrams. Every answer must show its source page, and people must only see what they are allowed to open.

The first version worked in a demo but got only half the answers right. This is how I traced the problem through the pipeline and fixed it, part by part.

![Before and after: correct answers rose from 51% to 78%, wrong answers fell from 20% to 9%, at twice the time and three times the cost](docs/images/scorecard.png)

*The customer is fictional. The documents, the system and the measurements are real.*

## What they get

Chen covers Citigroup and Jaya covers JPMorgan. They ask the same question, and each gets an answer from their own file, with the page beside it.

![Chen asks for net income in 2024 and gets Citigroup's figure. Jaya asks the same and gets JPMorgan's](docs/images/demo.png)

## The first version, and what it became

I started with the standard recipe: extract the text, cut it into pieces, search by meaning, and let a model answer from the top five. It got **51%** right. Rather than swap the model, I followed the failures back through each stage.

![Architecture before and after](docs/images/architecture.png)

## Part one: getting the answers right

I compared options on one set of questions and kept 341 others for the final score, so the figures below differ slightly from the headline.

### 1. The system was misreading the PDFs

**What was wrong.** Plain text extraction flattens tables, so figures lose their row and column labels. The clue came from a check that compares every quote with the source: 36 of 341 answers had a quote it could not match.

**What I changed.** A layout reader now keeps tables and headings intact, and a vision model describes diagrams and scans.

**Why this option**

| Option | Correct answers | One-off cost |
|---|---|---|
| Plain text | 69% | None |
| **Layout reader** | **78%** | About 80 minutes on a laptop |
| Layout reader + picture descriptions (in use) | 76% | The same, plus $0.39 |

*Measured with the rest of the final design in place.*

**The trade-off:** slower loading for better answers, which is worth it because each page is read once. Picture descriptions did not improve the score; the 2-point gap is within chance. I kept them so that scanned pages with no text can still be found, and they are the first thing I would cut.

### 2. Part numbers were not being found

**What was wrong.** Search by meaning understands "engine fire" but not `AN-124`. It found only 8 of 38 codes.

**What I changed.** A keyword search now runs beside it, and the two result lists are merged.

**Why this option**

| Option | Codes found in top 5 | Right page in top 5, ordinary questions |
|---|---|---|
| Meaning only | 8 of 38 | 80% |
| Keywords only | 36 of 38 | 79% |
| **Both, merged** | **35 of 38** | **82%** |

**The trade-off:** a second index to store, and one code lost compared with keywords alone. In return, one search box handles both kinds of question, with no noticeable delay.

### 3. The right page was found, but too far down the list

**What was wrong.** A correct page was in the top 30 results 96% of the time, but in the top five only 82% of the time. The model never saw the rest.

**What I changed.** A low-cost model now reads the top 30 passages and picks the best six.

**Why this option**

![Five options compared by answer quality, time and cost](docs/images/designs.png)

**The trade-off:** about 2.5 seconds and $0.57 per 1,000 questions more than simply passing 15 passages, for 8 points more correct answers. I chose accuracy, because a wrong maintenance or finance answer costs more than a short wait. For a live chat I would choose the 15 passages, which is also the fallback if the reranker fails. A small local reranker added 1.5 seconds and no clear gain in search quality, so I dropped it.

## Part two: making it safe to run

### 4. People could see files they should not

**What was wrong.** With no permission check, 853 of 996 searches returned a rival analyst's file. The obvious fix, removing those results afterwards, left 622 searches with nothing at all.

**What I changed.** The permission rule now runs inside both searches, so a forbidden passage is never ranked.

**Why this option**

![Leaks and empty results for three ways of checking permissions](docs/images/permissions.png)

**The trade-off:** every passage carries a copy of its access list, which must be kept in step with the source system. That is easier to manage than a separate index per team, where shared files would be stored many times. Removing access takes effect in about 0.1 seconds once the index is told.

### 5. A one-line edit meant reloading the whole document

**What was wrong.** Annual reports run to thousands of passages, and reloading everything for one edit wastes time and money.

**What I changed.** Each passage gets an ID made from its content, so only changed passages are replaced.

**Why this option**

| Option | Passages sent to the embedding model after one edit |
|---|---|
| Reload the document | 4,095 |
| **Replace only what changed** | **1**, searchable in 1.6 seconds |

**The trade-off:** the page number is part of the ID, so text that moves to another page counts as changed. I accepted that because citations must point to the right page.

### 6. Saved answers could be the wrong answers

**The risk.** Reusing answers for *similar* questions saves money, but "net income in 2024" and "net income in 2023" look almost the same to a model.

**What I built.** An answer is reused only for the same words and the same access. Any document or permission change clears the cache.

**Why this option**

| Option | Right answer reused | Wrong answer served |
|---|---|---|
| Similar questions, loose match (0.80) | 9 of 10 | 8 of 10 |
| Similar questions, strict match (0.95) | 0 of 10 | 3 of 10 |
| **Same words only** | Repeats only | None from look-alike questions |

**The trade-off:** fewer saved answers, so a higher model bill. A wrong figure delivered instantly is worse than a slower right one.

### 7. The collection will grow

**The risk.** Comparing a question with every passage is fine today, but takes about a second at 1 million passages.

**What I built.** The database uses an HNSW index, which checks a small set of likely matches instead of everything.

**Why this option**

![Search time at 100,000 and 1 million passages, with and without an index](docs/images/scale.png)

**The trade-off:** it misses 0.1% of the best matches and takes 8 minutes to build at 1 million passages, but is 19 times faster. Below about 20,000 passages it is not needed, and the database skips it. The larger collections were made by altering real passages.

## Other choices

| Part | Choice | Why | What it costs |
|---|---|---|---|
| Search database | Qdrant | Meaning, keywords and permissions in one query | One more service to run |
| Embeddings | OpenAI small, cut to 512 numbers | A third of the memory for 2 points fewer hits | Text goes to an outside API |
| Passages | Never cross a page | Every citation points to an exact page | Text that runs over a page is split |
| Answer model | GPT-6 Luna, low effort | The whole pipeline costs about $1 per 1,000 questions | Weaker when an answer spans many pages |
| Framework | None | Every step is visible and testable | More code to maintain |

## Before a real rollout

- **9% of answers are still wrong.** In the ones I read, it usually missed items in a long list or said something was missing when it was there. I would fix that next.
- **Permissions are set in code here.** A real system must sync them from a source such as SharePoint, and any delay in that sync is a security gap.
- **Answers were graded by a stronger model.** I would have the customer's own experts check a sample.
- **It runs on one laptop.** Answers typically take 6 seconds, and 5% take over 13. The cache lives in memory, so several servers would need a shared one.

How each number was measured: [docs/measurements.md](docs/measurements.md).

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

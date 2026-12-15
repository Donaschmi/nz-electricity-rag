# nz-electricity-rag

[![CI](https://github.com/Donaschmi/nz-electricity-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Donaschmi/nz-electricity-rag/actions/workflows/ci.yml)

A small, production-shaped **retrieval-augmented generation (RAG)** assistant over public
New Zealand electricity market documentation from the
[Electricity Authority](https://www.ea.govt.nz/). It answers **only** from indexed
sources, **cites every claim**, **declines** when the index has nothing relevant,
respects **document access labels**, keeps its index **in sync** with the source
website, and **fails CI if retrieval quality drops**.

The retrieval layer runs on **Azure AI Search** (Free tier) or, with identical behaviour,
on a local **DuckDB** file, so the full test and evaluation suite runs in CI with no
cloud credentials.

```text
$ emrag ask "Who calculates the final prices for each trading period?"
The clearing manager uses the dispatch price to calculate about 12,000 final prices
every day (one price for each trading period at each node), which are then published
through the wholesale information trading system. [1] ...

Sources:
  [1] Spot market — Calculating prices
      https://www.ea.govt.nz/industry/wholesale/spot-market/
  [4] APIs and tools — vSPD (vectorised Scheduling, Pricing and Dispatch)
      https://www.ea.govt.nz/data-and-insights/tools-and-apis/

$ emrag ask "When is the price spike flag raised?"            # public user
I can't answer that from the indexed sources.  (reason: model found no answer in sources)

$ emrag ask "When is the price spike flag raised?" --as staff
A price spike flag is raised when the final spot price at a reference node exceeds
$500/MWh for three or more consecutive trading periods. [1]

Sources:
  [1] Internal reference: dashboard metric definitions — Price spike flag
      internal://dashboard-metric-definitions.md

$ emrag ask "How do I make a pavlova?"
I can't answer that from the indexed sources.  (reason: best similarity 0.52 < 0.65)
```

Output above is from CI, in the free `extractive` answer mode (no LLM). With
`EMRAG_LLM=azure_openai` the same retrieval feeds a chat model that writes a short
answer with the same `[n]` citations.

## What it demonstrates

| Capability | Where |
|---|---|
| Ingestion: fetch, extract, chunk, enrich with metadata (URL, title, section path, date, content hash, access label) | [`fetch.py`](src/emrag/fetch.py), [`extract.py`](src/emrag/extract.py), [`chunk.py`](src/emrag/chunk.py) |
| Embeddings and a hybrid (BM25 + vector) index returning chunks with their sources | [`embed.py`](src/emrag/embed.py), [`stores/`](src/emrag/stores) |
| Grounded answers with numbered citations, and declining when nothing relevant is found | [`answer.py`](src/emrag/answer.py), [`llm.py`](src/emrag/llm.py) |
| Index sync: changed docs re-indexed by hash, deleted docs removed, re-runs are no-ops | [`sync.py`](src/emrag/sync.py), [`sync.yml`](.github/workflows/sync.yml) |
| Permission-aware retrieval (public vs staff), filtered inside the search engine | [`stores/azure_search.py`](src/emrag/stores/azure_search.py), [`tests/test_permissions.py`](tests/test_permissions.py) |
| Retrieval-quality evaluation (hit rate, recall@k, MRR, leakage, abstention) as a CI gate | [`evaluation.py`](src/emrag/evaluation.py), [`eval/questions.yaml`](eval/questions.yaml) |
| CI/CD: lint, unit tests, idempotency check, evaluation gate, scheduled source sync | [`.github/workflows/`](.github/workflows) |

## Architecture

```mermaid
flowchart LR
  subgraph sources [Sources]
    Y[sources.yaml<br/>49 EA pages] --> F
    L[data/internal/*.md<br/>staff-only notes]
  end
  subgraph ingest ["Ingestion (idempotent)"]
    F[fetch<br/>conditional GET] --> S[(data/snapshot<br/>committed, gzip)]
    S --> X[extract<br/>title, sections, date]
    L --> X
    X --> H[content hash]
    H --> D{compare with<br/>index state}
    D -- new / changed --> C[chunk + metadata] --> E[embed<br/>bge-small, 384-d] --> U[upsert, then<br/>delete stale chunks]
    D -- unchanged --> N[skip]
    D -- gone --> R[delete doc's chunks]
  end
  U --> I[(Index<br/>Azure AI Search<br/>or DuckDB)]
  R --> I
  I -. doc_id + content_hash per chunk .-> D
  Q[question + user groups] --> RT[hybrid search<br/>BM25 + vector, RRF<br/>access pre-filter]
  I --> RT --> G{best similarity<br/>≥ threshold?}
  G -- no --> A0[decline]
  G -- yes --> LLM[LLM with numbered sources] --> V{valid citations?}
  V -- no --> A0
  V -- yes --> A1[answer + sources]
  RT --> EV[eval: hit rate, recall@k,<br/>MRR, leakage] --> CI[CI gate]
```

**Pipeline in one paragraph.** `emrag fetch` downloads the pages listed in
`sources.yaml` into a committed snapshot. `emrag ingest` extracts each page into
heading-scoped sections, hashes the extracted content, and compares the hashes with
what the index already holds: only new or changed documents are chunked and embedded,
and documents that disappeared from the sources are deleted from the index.
`emrag ask` embeds the question, runs a hybrid keyword + vector search restricted to
the documents the user may see, declines if nothing is similar enough, and otherwise
asks the LLM to answer from numbered sources and validates the citations it returns.

### Local and Azure backends behind one interface

```python
class VectorStore(Protocol):
    def ensure_schema(self, dim: int) -> None: ...
    def upsert(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None: ...
    def delete(self, chunk_ids: Sequence[str]) -> None: ...
    def indexed_docs(self) -> dict[str, IndexedDoc]: ...  # the sync state
    def search(self, text: str, vector: np.ndarray, k: int, groups: Sequence[str]) -> list[Hit]: ...
```

| Concern | DuckDB (local, CI) | Azure AI Search (Free tier) |
|---|---|---|
| Keyword search | `fts` extension, BM25 over title/section/text | BM25 on `searchable` fields, `en.microsoft` analyzer |
| Vector search | exact `array_cosine_similarity` (3k chunks: milliseconds) | HNSW, cosine, `Collection(Edm.Single)` field |
| Fusion | Reciprocal Rank Fusion, k = 60 (`rrf_fuse`) | native hybrid query (RRF) |
| Permission filter | `WHERE list_has_any(access, $groups)` in both sub-queries | `access/any(g: search.in(g, 'public,staff', ','))` with `vector_filter_mode="preFilter"` |
| Upsert / delete | `DELETE` + `INSERT` by `chunk_id` | `merge_or_upload_documents` / `delete_documents` |
| Schema | `CREATE TABLE` | built in code: `emrag azure-schema` prints the index JSON |

## Design decisions

1. **An explicit source list instead of a crawler.** `sources.yaml` is reviewable in a
   pull request, makes the corpus reproducible, and turns "remove a source" into a
   one-line change whose effect (its chunks are deleted) is easy to demonstrate.

2. **A committed snapshot of the corpus.** CI evaluates against `data/snapshot/`, not the
   live site. If the evaluation fails, it means retrieval got worse, never "the website
   changed overnight". The live site is exercised by the weekly `sync.yml` workflow,
   which commits snapshot changes and pushes them into Azure. Pages are stored as
   deterministic gzip, and a fingerprint that ignores volatile markup (bundle hashes,
   CSRF tokens) stops a redeploy of the website from rewriting the snapshot.

3. **Failure-safe fetching.** HTTP 404/410 means a page is gone, so it leaves the snapshot
   and its chunks are deleted. Timeouts and 5xx errors keep the previous copy. A flaky
   network must never delete content from the index.

4. **Hash extracted content, not raw HTML.** The content hash covers title, section
   text and access label. Cosmetic HTML changes do not trigger re-embedding, while a
   text edit or a re-labelled document (public → staff) does.

5. **The index is the sync state.** Every chunk stores its `doc_id` and the document's
   `content_hash`, and `indexed_docs()` reads them back from the index. There is no
   separate manifest that could drift out of step with what is actually searchable,
   and a sync run on a fresh machine (e.g. a CI runner) behaves correctly.

6. **Upsert first, delete stale chunks second.** A changed document never has a moment
   with zero chunks in the index. Chunk ids are deterministic (`{doc_id}__{ordinal}`),
   so re-indexing overwrites, and only the surplus ids from a now-shorter document are deleted.
   Running `emrag ingest` twice in a row writes nothing, and CI asserts it.

7. **Heading-aware chunking with contextual headers.** Chunks never span two sections, so
   every citation can name a section. Long sections are split into ~220-word windows on
   sentence boundaries with ~40 words of overlap. Sections under 40 words are merged into
   the next one. The text that gets embedded is prefixed with `title — section path`, which
   restores the context a chunk lost when it was cut out of the page.

8. **Hybrid retrieval with Reciprocal Rank Fusion.** BM25 catches exact terms (WITS, vSPD,
   "Part 11A"), vectors catch paraphrases ("wild swings in wholesale prices" → hedge
   market). RRF combines rankings rather than raw scores, so BM25 scores and cosine
   similarities never need to share a scale. It is also what Azure AI Search does, so
   local and cloud results line up.

9. **Permissions are enforced in the search engine, before ranking.** The access filter is
   part of the query (pre-filter), not a post-processing step, so restricted text never
   reaches the application, the prompt or the logs. Leakage is a CI metric with a hard
   limit of zero. The group names are validated before they go into the filter
   expression, to prevent filter injection. In production the groups would be Entra ID
   group object ids taken from the caller's token.

10. **Two independent guards against unsupported answers.** (a) A retrieval gate: if the
    best cosine similarity is below `EMRAG_MIN_SCORE`, the LLM is never called. (b) The
    prompt requires `[n]` citations and an explicit `INSUFFICIENT_CONTEXT` reply, and the
    code rejects answers with no valid citations. The evaluation shows why both are
    needed: out-of-scope questions score ≤ 0.62, but staff-only questions asked by a public
    user score ~0.70, because public pages on the same topic exist. Similarity alone
    cannot tell "related" from "contains the answer"; the model-level guard has to.

11. **Embeddings: `BAAI/bge-small-en-v1.5` via fastembed.** It's free, runs on CPU in CI
    (ONNX, no PyTorch), has no API key to manage, and is deterministic, so evaluation scores
    are reproducible. The trade-off is lower quality than large hosted models. Swapping to
    Azure OpenAI `text-embedding-3-small` means implementing the 2-method `Embedder` protocol
    and re-indexing. The store refuses to mix vector sizes, because vectors from different
    models are not comparable.

12. **LLM: a small chat model on Azure OpenAI, plus an extractive mode.** Generation is
    pluggable (`EMRAG_LLM`). `azure_openai` keeps the whole stack on Azure and costs
    cents for a demo. `extractive` (the default) quotes the best-matching sentence from each
    top source: it costs nothing and needs no network, so CI exercises the full answer
    path. (GitHub Models, a common free option, was retired in July 2026.)

13. **Evaluate retrieval, not prose, in CI.** Retrieval metrics are deterministic, cheap
    and need no secrets, so they can block a merge. Answer faithfulness needs an LLM judge
    and costs money per run, so it is listed under next steps rather than gated.

## Evaluation

37 hand-written questions in [`eval/questions.yaml`](eval/questions.yaml): 14 phrased
close to the source, 14 paraphrased with little keyword overlap, 3 staff-only questions
asked by staff, 2 staff-only questions asked by a public user (must not leak, should
decline), and 4 out-of-scope questions. Metrics are measured at document level (did we
retrieve the right *source*?) with k = 5.

<!-- EVAL:START -->
| Metric | Hybrid | Vector only | Keyword only | CI threshold |
|---|---|---|---|---|
| hit rate@5 | 0.968 | 0.968 | 0.871 | ≥ 0.90 |
| recall@5 | 0.887 | 0.887 | 0.807 | ≥ 0.80 |
| MRR | 0.871 | 0.876 | 0.765 | ≥ 0.80 |
| permission leakage | 0 | — | — | = 0 |

Same questions against **Azure AI Search** (Free tier, same chunks and vectors):

| Metric | Hybrid | Vector only | Keyword only |
|---|---|---|---|
| hit rate@5 | 0.871 | 0.968 | 0.807 |
| recall@5 | 0.812 | 0.887 | 0.731 |
| MRR | 0.825 | 0.876 | 0.790 |
| permission leakage | 0 | — | — |
<!-- EVAL:END -->

Full report, including per-question misses and the similarity calibration used to set
the decline threshold: [`eval/results.md`](eval/results.md), regenerated on every CI run
and shown in the run's summary.

**Local vs Azure.** Vector-only results are identical on both backends, as they should be:
same vectors, cosine metric, and HNSW finds the exact neighbours at this size. The gap is
entirely on the keyword side. Azure's `en.microsoft` analyzer and BM25 settings rank
differently from DuckDB's Porter stemmer, and with standard (equal-weight) RRF, weaker keyword
rankings displace good vector hits on paraphrased questions. Giving the vector query twice the
weight in the fusion (`EMRAG_VECTOR_WEIGHT=2`, i.e. Azure's `VectorizedQuery.weight`) raised
Azure hybrid hit rate to 0.903, but lowered local hybrid to 0.935. With 31 answerable
questions, either change is a single question or two, so the default stays at standard RRF
and the knob is documented rather than tuned to this small set. The local index is the CI
gate. The Azure evaluation runs on every push to `main` as a report, so a difference between
the backends is visible without blocking merges on a free-tier service.

**What the numbers say.** Vector search does the heavy lifting on this corpus. Keyword-only
retrieval misses most of the paraphrased questions. Hybrid does not beat vector-only on this
question set (the honest finding). It is kept because it protects exact-term queries (product
names, Code part numbers, ICP identifiers) that small embedding models handle poorly and that
this paraphrase-heavy set under-represents. The next step is adding exact-term questions to
the set, then deciding with data. The one consistent miss (`cant-afford-bill`) retrieves the
general retail and bill pages instead of the hardship page: a candidate for query rewriting
or a reranker.

## Running it

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv venv && uv pip install -e ".[azure,dev]"
cp .env.example .env              # defaults: local DuckDB, extractive answers

pytest -q                         # 35 unit tests, no network
emrag ingest                      # build the local index from data/snapshot (~1 min first time)
emrag ingest                      # again: new=0 changed=0 ... nothing written
emrag ask "What is an undesirable trading situation?"
emrag ask "What tolerance do we use for price drift?" --as staff
emrag eval                        # metrics + gate, writes eval/results.md

emrag fetch                       # refresh the snapshot from the live website
emrag ingest                      # re-index only what changed
```

**On Azure:** follow [`docs/azure-setup.md`](docs/azure-setup.md) (Free-tier AI Search and
a small chat deployment, ~30 minutes), then:

```bash
EMRAG_STORE=azure emrag ingest
EMRAG_STORE=azure EMRAG_LLM=azure_openai emrag ask "Who runs the electricity registry?"
```

Add `AZURE_SEARCH_ENDPOINT` and `AZURE_SEARCH_API_KEY` as repository secrets and CI
also evaluates the Azure index, and the weekly sync keeps it current.

## CI/CD

- **`ci.yml`** (every push and pull request): ruff lint + format check, unit tests, build
  the index from the snapshot, **re-run ingest and assert it is a no-op**, run the
  retrieval evaluation and **fail below the thresholds**, run demo questions, publish the
  report to the job summary. If Azure secrets are configured, a third job syncs the
  Azure index (verifying the re-run is a no-op) and evaluates it, report-only.
- **`sync.yml`** (weekly and on demand): fetch the live pages, commit the snapshot diff,
  and sync Azure AI Search.

## Project layout

```text
sources.yaml              explicit list of indexed web pages
data/snapshot/            committed gzip HTML + index.json (fetch metadata)
data/internal/            synthetic staff-only notes for the permission demo
src/emrag/
  fetch.py extract.py chunk.py embed.py sync.py retrieve.py answer.py llm.py
  evaluation.py cli.py config.py models.py sources.py
  stores/ base.py duckdb_store.py azure_search.py factory.py
eval/questions.yaml       evaluation set + CI thresholds
tests/                    unit tests (extraction, chunking, sync, permissions, answers, fetch, metrics)
docs/azure-setup.md       step-by-step Azure Free-tier setup
```

## Limitations and next steps

- **Small corpus, hand-written evaluation set.** The metrics catch regressions. They do not
  measure absolute quality. Next: grow the set from real user questions and add a few
  multi-hop questions.
- **Answer faithfulness is not gated.** Next: an LLM-as-judge check (does every cited source
  support its sentence?) on a nightly schedule rather than on every push.
- **Permissions are a label demo.** Groups come from a CLI flag. In production they would
  come from Entra ID group claims, stored as group ids in the `access` field.
- **Dates.** The source site publishes no last-modified dates or HTTP validators, so
  "as of" shows the date this version of a page was first fetched.
- **HTML only.** The 1,777-page consolidated Code PDF is not ingested. Next: PDF extraction
  with page-number citations, which also needs chunking by Code clause.
- **No reranker or query rewriting.** A cross-encoder reranker on the top 20 would likely fix
  the remaining misses. Azure's semantic ranker is the managed equivalent (it is not
  available on the Free tier).
- **Free-tier operational limits.** No SLA, 50 MB, and a free service can be reclaimed after
  long inactivity. Production would use Basic or above with managed identity instead of API keys.

## Data and licence

Website content © Electricity Authority, reused under
[CC BY 4.0](https://www.ea.govt.nz/copyright-disclaimer-transparency/). The Electricity
Industry Participation Code is not subject to copyright. Documents in `data/internal/` are
**synthetic**, written for this project to demonstrate permission-aware retrieval.

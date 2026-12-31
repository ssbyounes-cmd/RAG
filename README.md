*This project has been created as part of the 42 curriculum by ychoucho.*

# RAG against the machine

## Description

A Retrieval-Augmented Generation (RAG) system that answers questions about the
vLLM 0.10.1 codebase. It indexes the Python, Markdown and text files of the
repository, retrieves the most relevant snippets for a question, and passes
them to a small local model (`Qwen/Qwen3-0.6B`) to generate an answer.
Retrieval quality is measured with recall@k.

## Instructions

### Requirements

- [uv](https://docs.astral.sh/uv/)
- Python 3.13 or later (see `pyproject.toml`)
- Several GB of free disk space for the dependencies and model weights
- Network access on the first run, to download the models

### Installation

```bash
make install        # runs: uv sync
```

### Data layout

```
data/raw/vllm-0.10.1/              corpus to index
data/datasets/UnansweredQuestions/ questions
data/datasets/AnsweredQuestions/   ground truth
data/processed/                    index (generated)
data/output/                       results (generated)
```

Run every command from the repository root.

### Makefile rules

| Rule | Action |
|---|---|
| `make install` | Install dependencies |
| `make run ARGS='...'` | Run a CLI command |
| `make debug ARGS='...'` | Run a CLI command under `pdb` |
| `make clean` | Remove Python caches |
| `make lint` | Run flake8 and mypy |
| `make lint-strict` | Run flake8 and mypy in strict mode |

## Example usage

Build the index (required before searching):

```bash
uv run python -m src index --max_chunk_size 2000
```

Search or answer a single question:

```bash
uv run python -m src search "How to configure the OpenAI server?" --k 5
uv run python -m src answer "How to configure the OpenAI server?" --k 5
```

Search a whole dataset:

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

Generate answers from those results:

```bash
uv run python -m src answer_dataset \
  --student_search_results_path \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

Evaluate against the ground truth:

```bash
uv run python -m src evaluate \
  --student_search_results_path \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

## System architecture

```
data/raw -> parser + chunking -> BM25 index + embeddings -> data/processed
question -> BM25 ranking + semantic ranking -> rank fusion -> top-k sources
top-k sources -> prompt -> Qwen3-0.6B -> answer (JSON)
```

| Module | Role |
|---|---|
| `cli.py` | Python Fire commands and shared paths |
| `parser.py`, `chunking.py` | Read files, split them, locate each chunk |
| `index.py` | Build and save the indexes |
| `bm25.py` | Tokenizer and BM25, written from scratch |
| `embeddings.py` | Semantic index with `all-MiniLM-L6-v2` |
| `hybrid.py` | Reciprocal Rank Fusion of both rankings |
| `search.py` | Single and dataset retrieval |
| `llm.py`, `answer.py` | Prompt building and answer generation |
| `evaluate.py` | Recall@k |
| `models.py` | Pydantic data models |

## Chunking strategy

Chunks are at most `--max_chunk_size` characters (default and maximum: 2000).
Each one is stored with its file path and character range. Whitespace-only
chunks are discarded.

- **Python:** split recursively on `class`, `def`, indented `def`, blank lines,
  newlines and spaces. Only oversized pieces move to the next separator. A
  fixed-size cut is the last resort.
- **Markdown and text:** use the first separator (`##`, `###`, blank line,
  newline, space) for which every piece fits. If none does, the file is cut at
  fixed widths.

In both cases, neighbouring small pieces are then merged up to the size limit.

## Retrieval method

### Tokenization

Text is lowercased, tokenized with `re.findall(r"[a-zA-Z0-9]{2,}", ...)` and
filtered against a stopword list. The file name is prepended to each chunk, so
its words are searchable.

### IDF

$$\mathrm{IDF}(t) = \ln\left(1 + \frac{N - n_t + 0.5}{n_t + 0.5}\right)$$

- $N$: total number of chunks
- $n_t$: number of chunks containing the term $t$

Rare terms get a higher weight than common ones.

### BM25

$$\mathrm{score}(D, Q) = \sum_{t \in Q} \mathrm{IDF}(t) \cdot
\frac{f_{t,D} \cdot (k_1 + 1)}
{f_{t,D} + k_1 \cdot \left(1 - b + b \cdot
\frac{|D|}{\mathrm{avgdl}}\right)}$$

- $f_{t,D}$: frequency of $t$ in chunk $D$
- $|D|$: length of $D$ in tokens
- $\mathrm{avgdl}$: average chunk length in tokens
- $k_1 = 1.5$: term frequency saturation
- $b = 0.75$: strength of length normalization

### Semantic search and fusion

Chunks and queries are embedded with `all-MiniLM-L6-v2` and compared by cosine
similarity. The model only reads the first 256 word pieces of each input. The
BM25 and semantic rankings are merged with Reciprocal Rank Fusion:

$$\mathrm{RRF}(D) = \sum_{r \in R} \frac{1}{60 + \mathrm{rank}_r(D)}$$

where $R$ is the set of rankings containing $D$ and ranks start at 0.

## Answer generation

The retrieved chunks are joined in rank order into a prompt that tells the
model to use only this context, and to say it does not know otherwise. The
context is truncated if it would exceed the model's input budget. Decoding is
greedy, with thinking mode disabled.

## Performance analysis

Targets: recall@5 of at least 80% on docs and 50% on code, indexing in at most
5 minutes, and 200 questions searched in at most 90 seconds.

| Dataset (public) | R@1 | R@3 | R@5 | R@10 |
|---|---|---|---|---|
| Docs | 47.0% | 74.0% | 82.0% | 88.0% |
| Code | 30.3% | 60.6% | 69.7% | 77.8% |

| Measure | Result |
|---|---|
| Indexing time | 3m 15s |
| Search time for 200 questions | 0m 9s |

## Design decisions

- **BM25 over TF-IDF:** it saturates term frequency and normalizes by length.
- **Hybrid retrieval:** BM25 matches exact identifiers, while embeddings help
  with paraphrased questions.
- **Rank fusion:** it uses ranks only, so the two score scales never need to be
  normalized.
- **Load once:** dataset commands reuse the loaded index and models.
- **Strict evaluation:** `evaluate` rejects datasets containing questions
  without sources.

## Challenges faced

Reaching high recall was hard. Three changes addressed it:

- **Expanding the stopword list**, including question words such as "how" and
  "why", to reduce noise in queries.
- **Better tokenization:** `re.findall(r"[a-zA-Z0-9]{2,}", text.lower())` keeps
  only alphanumeric tokens of two characters or more.
- **Adding the file name as tokens**, so a question that mentions a file or
  feature favors the matching file.

## Resources

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](
  https://arxiv.org/abs/2005.11401) (Lewis et al., 2020)
- [Okapi BM25](https://en.wikipedia.org/wiki/Okapi_BM25)
- [Sentence Transformers documentation](https://sbert.net/)
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Python Fire](https://github.com/google/python-fire)
- [Attention Is All You Need](https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf) (Vaswani et al., 2017)
- [Chapter 17: Encoder- and Decoder-Style Transformers](https://sebastianraschka.com/books/ml-q-and-ai-chapters/ch17/) (Sebastian Raschka, *Machine Learning Q and AI*)


### Use of AI

AI was used to:

- Review and deepen my understanding of core retrieval concepts and algorithms,
  including BM25, Reciprocal Rank Fusion (RRF), and lexical vs. semantic search.
- Brainstorm and evaluate potential strategies for improving recall@k scores.
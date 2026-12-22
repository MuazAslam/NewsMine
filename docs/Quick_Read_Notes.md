# NewsMine — Quick Revision Notes

---

## Problem

News platforms have **duplicate articles** (same story, different wording). This ruins recommendations, inflates popularity counts, and wastes reader time. We build a pipeline to: detect duplicates → group topics → find reading patterns → rank stories → recommend articles.

---

## Dataset: MIND-small

One week of real Microsoft News user data (Nov 9-15, 2019).

**news.csv** — 65,238 unique articles:

- `news_id` — unique ID, links articles to clicks
- `category` (18) / `subcategory` (270) — ground truth for evaluating our clustering
- `title` + `abstract` — combined into cleaned text (median 37 words) for all NLP tasks

**behaviors.csv** — 230,117 impressions from 94,057 users:

- `user_id` — anonymous user, links behavior across sessions
- `time` — timestamp, gives us reading order for PageRank edges
- `history` — previously clicked articles (reading profile)
- `impressions` — `N55689-1 N35729-0` where **1=clicked, 0=ignored**. The 0s are negative examples for recommendation evaluation

**Removed**: url, title_entities, abstract_entities, embedding files — our pipeline uses raw text + clicks, not entity/neural features.

---

## Module 1: Data Preparation

### Text Cleaning

Lowercase → strip accents → remove punctuation → collapse whitespace → combine title+abstract.

- **Punctuation removed** — safe because our algorithms (shingling, TF-IDF) compare word sequences, not punctuation
- **Stopwords kept** — shingling needs them ("the cat sat" ≠ "cat sat"); TF-IDF auto-downweights them via IDF

### MapReduce (Dean & Ghemawat, 2004)

Four phases: **Map → Combine → Shuffle → Reduce**

**Chunking**: 5,000 records per chunk (positional split). Doesn't matter which records land together — shuffle regroups by key anyway.

**Combiner**: Local pre-aggregation per chunk BEFORE shuffle. Only works if operation is **associative + commutative** (like addition). Reduced Job 1 intermediate pairs from 2.3M → 265K (**88.7% reduction**).

### Job 1: Term Counts (combiner=ON)

- Each word emits `(word, (count_in_doc, 1))` — the `1` counts one document
- Reducer sums → `(total_count, doc_freq)` per word
- **doc_freq** feeds IDF: `"the"` in 50,233 docs → IDF=0.26 (useless). Rare word in 10 docs → IDF=8.79 (highly discriminative)
- **Used by**: Module 4 (TF-IDF clustering), Module 7 (user profiles)

### Job 2: Click Histories (combiner=OFF)

- History clicks get `time=-1` (sorts first), impression clicks get actual timestamp
- Reducer sorts by time → deduplicates → produces one ordered click list per user
- No combiner because **sorting is not associative** — you need all values together
- **Same output, three different uses**:
  - Module 5: extracts **topics** → basket for association rules
  - Module 6: extracts **order** → directed edges for PageRank
  - Module 7: extracts **articles** → user profile for recommendations

### Outputs (5 parquet files)

| File                                   | What                         | Used By                            |
| -------------------------------------- | ---------------------------- | ---------------------------------- |
| `news_clean.parquet` (65K rows)      | Cleaned articles             | Modules 2, 4, 7                    |
| `term_counts.parquet` (64K rows)     | Word frequencies             | Module 4 (TF-IDF)                  |
| `click_histories.parquet` (94K rows) | Ordered user clicks          | Modules 5, 6, 7                    |
| `sessions.parquet` (230K rows)       | Per-impression click summary | Module 6 (co-click graph)          |
| `click_stream.parquet` (8.5M rows)   | Every show/click event       | Module 3 (Bloom filter, reservoir) |

---

## Module 2: Duplicate Detection

### Why duplicates corrupt everything downstream

- Topic clustering double-counts stories
- Association rules find false patterns
- PageRank inflates duplicate articles' scores
- Recommendations repeat the same story

### Pipeline: Shingling → MinHash → LSH → Verify → Group

**Step 1 — Shingling (k=3 word n-grams)**

- `"the cat sat on mat"` → `{"the cat sat", "cat sat on", "sat on mat"}`
- Hashed with CRC32 (deterministic, unlike Python's salted hash)

**Why WORD shingles, not CHAR?** Our texts are already cleaned (no typos/spelling variations). Word shingles capture **phrase overlap** ("do these articles discuss the same things?") while char shingles produce meaningless fragments (`"trum"`, `"rump"`). Char shingles are better for typo-heavy or multilingual text — not our case.

**Why k=3?** Depends on our median text length (37 words):

- k=1: any two sports articles share `"game"`, `"team"` → massive false positives
- k=2: common phrases like `"new york"` match unrelated articles
- **k=3**: `"trump meets biden"` is specific enough to indicate same story
- k=5: too specific — small rewording breaks the match, only 33 shingles total, recall drops

**Step 2 — MinHash (128 permutations)**

- Compresses each shingle set into a 128-number signature
- `P(h(A) = h(B)) = Jaccard(A,B)` — signature comparison approximates true similarity
- Uses universal hash functions: `h_i(x) = (a_i * x + b_i) mod p`
- 128 permutations → ±9% error, divisible into 32×4 for LSH

**Step 3 — LSH (32 bands × 4 rows)**

- Divides signature into 32 bands of 4 rows
- Two docs are **candidates** if they match in ALL rows of ANY band
- **S-curve**: `P(candidate) = 1 - (1 - s^r)^b`

**Why b=32, r=4?** We need `b × r = 128`. Compare options:

| Config              | Threshold      | P at J=0.3   | P at J=0.5    | P at J=0.8       | Problem                                        |
| ------------------- | -------------- | ------------ | ------------- | ---------------- | ---------------------------------------------- |
| b=16, r=8           | 0.72           | 0%           | 0.2%          | 83%              | Too strict — misses J=0.5 duplicates          |
| **b=32, r=4** | **0.42** | **7%** | **68%** | **99.99%** | **Catches J≥0.5, low noise from J<0.3** |
| b=64, r=2           | 0.12           | 83%          | 99.9%         | 100%             | Too loose — floods with false candidates      |

b=32, r=4 threshold (0.42) sits just below our verification threshold (0.5) — catches nearly all true pairs while keeping false candidates low.

**Step 4 — Verification (threshold = 0.5)**

- Compute exact Jaccard `J(A,B) = |A∩B| / |A∪B|` for each candidate pair
- **Why 0.5?** It means "more than half the phrases are shared" — a natural definition of near-duplicate. Below 0.3 = different articles, 0.3–0.5 = related but different stories, **≥0.5 = same story, different wording**.

**Step 5 — Connected Components**

- If A≈B and B≈C, then {A,B,C} form one duplicate group
- Groups let us keep one representative article, remove the rest

### How we established ground truth

We have **no labeled duplicate file**. Instead, we compute ground truth ourselves using a **sparse exact method**:

1. Build sparse matrix: rows = shingles, columns = documents
2. For every pair sharing ≥1 shingle, compute exact Jaccard
3. Keep all pairs with J ≥ 0.5 → this is the **complete true set** (no approximation)

Then evaluate LSH against it. This is possible at 65K articles. At millions of articles, only LSH would be practical — that's why we validate its accuracy now.

### Why LSH misses 5.74% of pairs

LSH is **probabilistic** — pairs near the threshold have a real chance of not matching in any band:

- At J=0.50: P(candidate) = 68% → **32% chance of being missed**
- At J=0.70: P(candidate) = 99% → almost never missed

The missed pairs are borderline duplicates (J just above 0.5). That's the tradeoff: process 65K articles in seconds vs hours, but miss ~6% of edge cases.

### Results

| Metric                  | Value                                        |
| ----------------------- | -------------------------------------------- |
| LSH candidates          | 43,464                                       |
| Verified pairs (J≥0.5) | 33,123                                       |
| Duplicate groups        | 1,219                                        |
| Precision               | 1.0 (every LSH pair is a real duplicate)     |
| Recall                  | 0.9426 (found 94.26% of all true duplicates) |
| F1                      | 0.9705                                       |

---

## Module 3: Stream Handling

**Problem**: 8.5M click events — can't store everything in memory in a real system. Two questions: "has this user seen this article?" and "what's trending right now?"

### Bloom Filter — "Has this article been seen before?"

- Probabilistic set membership: **no false negatives**, tunable false positive rate
- **Used for**: Module 7 recommendation filtering — don't re-recommend seen articles

**Parameters** (sized for n=22,771 unique articles, target FP=1%):

| Symbol             | Formula                     | Value                  |
| ------------------ | --------------------------- | ---------------------- |
| n (expected items) | from data                   | 22,771                 |
| p (target FP rate) | chosen                      | 1%                     |
| m (bit array size) | `-(n × ln(p)) / (ln2)²` | 218,261 bits (0.03 MB) |
| k (hash functions) | `(m/n) × ln2`            | 6                      |

**Double hashing** (Kirsch & Mitzenmacher, 2006): Only 2 real hashes computed (MD5 + SHA1), then combined to simulate 6: `h_i(x) = (h1(x) + i × h2(x)) % m`. Proven equivalent to 6 independent hashes.

**Results**:

- Observed FP rate: **0.145%** (7x better than 1% target — because duplicate insertions set same bits)
- False positives: only 33 out of 22,738 negatives
- Fill ratio: 46.6% (ideal ~50%)
- Memory: **0.03 MB** vs ~1.3 MB for Python set

**Stress test** across 5 FP rates (10%, 5%, 1%, 0.5%, 0.1%): actual FP closely matches target at every level. Going from 10% → 0.1% costs only 4x memory (0.01 → 0.04 MB) — the tradeoff is logarithmic.

### Reservoir Sampling — "What's trending right now?"

- Algorithm R (Vitter, 1985): fixed-size sample from unbounded stream
- For i-th item (i > k): replace random element with probability k/i
- Guarantees **every event has equal probability** of being in sample

**What it stores**: 10,000 tuples of `(news_id, user_id, clicked)` — queryable for CTR, top articles, category trends, user activity.

**Why replay the stream** instead of `pandas.sample(10000)`? Replay proves the algorithm works in **single-pass, bounded memory** without knowing stream size in advance. `pandas.sample()` loads the entire file into memory — defeats the purpose.

**Size sensitivity** (ran full 8.5M stream at 6 different k values):

| k                | CTR error       | Category MAE    | Verdict                     |
| ---------------- | --------------- | --------------- | --------------------------- |
| 100              | 0.05%           | 1.70%           | Too noisy                   |
| 1,000            | 0.35%           | 0.56%           | Decent                      |
| **10,000** | **0.15%** | **0.13%** | **Sweet spot**        |
| 50,000           | 0.02%           | 0.07%           | 5x memory for marginal gain |

**Limitation**: Reservoir samples **events**, not users. 10K events capture 8,735 unique users (9.3% of 94K). For user-count queries, you'd need HyperLogLog — different tool for different problem.

### Key insight

Both are **fixed-memory** structures processing an unbounded stream — Bloom filter (0.03 MB) + reservoir (1 MB) = **1 MB total** vs 1,029 MB for full DataFrame. 99.9% space savings.

## Pipeline Flow

```
news.csv + behaviors.csv
        │
Module 1: Clean text, MapReduce term counts + click histories
        │
Module 2: Shingling → MinHash → LSH → duplicate groups
        │
Module 3: Bloom filter + reservoir sampling on click stream
        │
Module 4: TF-IDF → K-Means topic clustering (TODO)
        │
Module 5: Apriori/PCY association rules on reading baskets (TODO)
        │
Module 6: PageRank on directed click graph (TODO)
        │
Module 7: Content-based + collaborative filtering recommendations (TODO)
        │
Module 8: Streamlit dashboard
```

---

## Key Decisions & Why

| Decision                               | Reason                                                                 |
| -------------------------------------- | ---------------------------------------------------------------------- |
| Stopwords kept                         | Shingling needs them; TF-IDF handles them automatically                |
| Combiner in Job 1, not Job 2           | Addition is associative; sorting is not                                |
| k=3 for shingles                       | Sweet spot for 37-word texts                                           |
| 128 MinHash permutations               | ±9% error, divides cleanly into 32×4 for LSH                         |
| 32 bands × 4 rows                     | Threshold ≈ 0.42 catches duplicates without too many false candidates |
| Directed PageRank graph                | Undirected makes PageRank ≈ popularity (useless)                      |
| Subcategories (270) for pattern mining | 18 categories too coarse for meaningful rules                          |

---

*NewsMine — Data Mining, Semester 5, UET Lahore*

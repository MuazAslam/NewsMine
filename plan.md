# NewsMine — Project Plan

## A Duplicate-Free News Grouping and Recommendation Platform

**Course**: Data Mining (Semester 5)
**Institute**: Institute of Data Sciences, UET Lahore
**Supervisor**: Ms Shanfa Irum

**Team**:
- Muaz Aslam (2024-DS-06)
- Muhammad Arslan (2024-DS-15)
- Muaz Islam (2024-DS-23)
- Muhammad Adil (2024-DS-27)
- Ayan Ahmad (2024-DS-40)

---

## 1. Project Overview

NewsMine is a single data-mining pipeline that processes the Microsoft News Dataset (MIND) to solve six interconnected problems in news aggregation:

1. **Near-duplicate detection** — find articles reporting the same story without comparing every pair
2. **Stream processing** — summarize a live click feed using fixed-memory structures
3. **Topic grouping** — cluster articles into coherent topics without predefined labels
4. **Pattern discovery** — find which topics readers consume together
5. **Story ranking** — rank articles by importance using link analysis
6. **Recommendation** — personalize article feeds for each reader

All six problems are solved as a connected pipeline of 8 modules, where the output of each feeds the next. The final product is an interactive Streamlit web app.

---

## 2. Dataset: MIND-small

The Microsoft News Dataset (MIND-small) contains real anonymized user behavior logs from Microsoft News over one week (Nov 9-15, 2019).

### 2.1 Download Links

Download the MIND-small dataset and extract into the project root:

- **Official MIND Dataset Page**: https://msnews.github.io/

**Important**: We use **MIND-small** (NOT the full MIND dataset). On the official page, scroll down to the section that says *"we release a small version of the MIND dataset"* and download these two links:
- **Training Set** (MIND-small)
- **Validation Set** (MIND-small)

Do NOT download the full MIND training/validation/test sets listed at the top of the page.

**Login required**: Clicking the download links redirects to Hugging Face (dataset `yjw1029/MIND`). You will see an "Access restricted" error. To fix this:
1. Create a free account on https://huggingface.co/ (or log in if you already have one)
2. Go back to the download link — it will now let you access the dataset
3. Accept the Microsoft Research License Terms on the MIND page before downloading

After downloading and extracting, place the folders in `data/raw/` so you have `data/raw/MINDsmall_train/` and `data/raw/MINDsmall_dev/`.

### 2.2 Raw Files

The original MIND TSV files have been converted to properly labeled CSVs with headers and cleaned:
- Timestamps normalized to consistent `MM/DD/YYYY HH:MM:SS AM/PM` format (train split had mixed 12/24-hour formats)
- Empty abstracts (~5%) filled with title text for better downstream shingling
- Unused columns (url, entities, embeddings) removed

| File | Location | Contents |
|------|----------|----------|
| `MINDsmall_train/news.csv` | `data/raw/` | 51,282 article rows (news_id, category, subcategory, title, abstract) |
| `MINDsmall_train/behaviors.csv` | `data/raw/` | 156,965 user impression rows (impression_id, user_id, time, history, impressions) |
| `MINDsmall_dev/news.csv` | `data/raw/` | 42,416 article rows |
| `MINDsmall_dev/behaviors.csv` | `data/raw/` | 73,152 user impression rows |

### 2.3 Key Dataset Facts (from Module 1)

| Metric | Value |
|--------|-------|
| Unique articles (after train/dev dedup) | 65,238 |
| Empty texts | 0 |
| Vocabulary size | 64,146 unique terms |
| Categories | 18 |
| Subcategories | 270 |
| Unique users | 94,057 |
| Total impressions | 230,117 |
| Total stream events | 8,584,442 |
| Median user click history length | 15 articles |
| Mean user click history length | 25.1 articles |
| Impressions with 2+ clicks | 27.9% |
| Median text length | 37 words |
| Time range | Nov 9-15, 2019 |

### 2.4 Data Format Details

**news.tsv** (tab-separated, no header, quoting disabled):
```
N55528  lifestyle  lifestyleroyals  The Brands Queen Elizabeth...  Shop the notebooks...  https://...  [entities]  [entities]
```
Columns: news_id, category, subcategory, title, abstract, url, title_entities, abstract_entities

**behaviors.tsv** (tab-separated, no header):
```
1  U13740  11/11/2019 9:05:58 AM  N55189 N42782 N34694...  N55689-1 N35729-0
```
Columns: impression_id, user_id, time, history (past clicks), impressions (shown articles with click labels)

- History: space-separated news_ids of articles clicked before the logging window
- Impressions: `NewsID-1` = clicked, `NewsID-0` = shown but not clicked

---

## 3. Project Directory Structure

```
DM/
  data/
    raw/                             # Raw MIND dataset (gitignored)
      MINDsmall_train/
        news.csv
        behaviors.csv
      MINDsmall_dev/
        news.csv
        behaviors.csv
    processed/                       # Output from Module 1 (parquet files, gitignored)
      news_clean.parquet
      term_counts.parquet
      click_histories.parquet
      sessions.parquet
      click_stream.parquet
  notebooks/                         # All Jupyter notebooks
    Module_1_Data_Preparation.ipynb    # Module 1 (COMPLETED)
    Module_2_Duplicate_Detection.ipynb # Module 2 (COMPLETED)
    Module_3_Stream_Handling.ipynb     # Module 3 (TODO)
    Module_4_Topic_Grouping.ipynb      # Module 4 (TODO)
    Module_5_Pattern_Discovery.ipynb   # Module 5 (TODO)
    Module_6_Story_Ranking.ipynb       # Module 6 (TODO)
    Module_7_Recommendation.ipynb      # Module 7 (TODO)
  docs/                              # Project documents
    NewsMine_...pdf                     # Project proposal
  results/                           # Metrics and outputs from each module (gitignored)
    prep_metrics.json
    dedup_metrics.json
    duplicate_pairs.parquet
    duplicate_groups.parquet
  Module_8_Streamlit_App/            # Module 8 app (TODO)
  plan.md                           # This file
  .gitignore
  requirements.txt
```

---

## 4. Data Flow Between Modules

Every module reads from `data/processed/` (written by Module 1) or from another module's output in `results/`, and writes its own outputs to `results/`.

```
Module 1 (Data Prep)
  ├── news_clean.parquet ──────────> Module 2 (Duplicate Detection)
  │                                 Module 4 (Topic Grouping)
  │                                 Module 7 (Recommendation)
  │                                 Module 8 (App)
  ├── term_counts.parquet ─────────> Module 4 (TF-IDF)
  ├── click_histories.parquet ─────> Module 5 (Pattern Discovery)
  │                                 Module 6 (Story Ranking)
  │                                 Module 7 (Recommendation)
  ├── sessions.parquet ────────────> Module 6 (PageRank graph)
  └── click_stream.parquet ────────> Module 3 (Stream Handling)

Module 2 outputs:
  ├── duplicate_groups.parquet ────> Module 8 (App)
  └── duplicate_pairs.parquet ─────> Module 8 (App)

Module 3 outputs:
  └── stream results (reservoir sample, Bloom filter stats) ──> Module 8

Module 4 outputs:
  └── topic clusters, cluster labels ──> Module 5, Module 8

Module 5 outputs:
  └── frequent itemsets, association rules ──> Module 8

Module 6 outputs:
  └── PageRank scores per article ──> Module 8

Module 7 outputs:
  └── per-user recommendations ──> Module 8

Module 8: Streamlit app reads everything from results/
```

---

## 5. Module Details

### Module 1: Data Preparation [COMPLETED]

**Notebook**: `notebooks/Module_1_Data_Preparation.ipynb`
**Status**: DONE

**What it does**:
1. Loads raw MIND TSV files from both train and dev splits
2. Deduplicates articles by news_id (train/dev share ~28K articles)
3. Cleans text: lowercase, strip accents/punctuation, collapse whitespace, combine title+abstract
4. MapReduce Job 1: Computes term frequency (total_count) and document frequency (doc_freq) for every word
5. MapReduce Job 2: Builds per-user ordered click histories by merging history clicks and impression clicks, deduplicating, and sorting by time
6. Builds sessions DataFrame (per-impression click summary)
7. Builds click_stream DataFrame (every shown/clicked event in time order)
8. Saves 5 parquet files to `data/processed/`
9. Saves `prep_metrics.json` to `results/`

**Key implementation details**:
- Text cleaning keeps stopwords intentionally (needed for shingling in Module 2; TF-IDF in Module 4 handles them)
- MapReduce uses `multiprocessing.Pool` for parallel map phase, `defaultdict` for shuffle, sequential reduce
- History clicks get time=-1 to sort before impression clicks; order index preserves original sequence
- Uses `n_workers=1` in notebook for stability on Windows

**Outputs**:
| File | Shape | Columns |
|------|-------|---------|
| `news_clean.parquet` | (65238, 5) | news_id, category, subcategory, title, text |
| `term_counts.parquet` | (64146, 3) | term, total_count, doc_freq |
| `click_histories.parquet` | (94057, 2) | user_id, clicks |
| `sessions.parquet` | (230117, 4) | impression_id, user_id, time, clicked |
| `click_stream.parquet` | (8584442, 4) | time, user_id, news_id, clicked |

---

### Module 2: Duplicate Detection [COMPLETED]

**Notebook**: `notebooks/Module_2_Duplicate_Detection.ipynb`
**Status**: DONE
**Input**: `data/processed/news_clean.parquet`
**Output**: `results/duplicate_groups.parquet`, `results/duplicate_pairs.parquet`, `results/dedup_metrics.json`

**What it must do**:
1. **Shingling**: Convert each article's cleaned text into a set of k-word shingles (default: 3-word). Hash shingles to 32-bit integers using CRC32 (deterministic, unlike Python's salted hash).
2. **MinHash Signatures**: For each document, compute a signature of length `num_perm=128` using universal hash functions `h_i(x) = (a_i * x + b_i) mod p`. The signature approximates Jaccard similarity.
3. **LSH Banding**: Divide each signature into `bands=32` bands of `rows=4` rows each. Two documents are candidates if they match in all rows of at least one band. Threshold ~ (1/32)^(1/4) ≈ 0.42.
4. **Verification**: For each candidate pair, compute exact Jaccard similarity of their shingle sets. Keep pairs with Jaccard >= threshold (default 0.5).
5. **Connected Components**: Build duplicate groups via connected components of the duplicate graph.
6. **Baselines**: Compare against:
   - Brute-force all-pairs Jaccard (O(N^2), only on small samples)
   - Sparse matrix exact method (practical on full corpus)
7. **Metrics**: Precision, recall, F1 of LSH pairs vs. exact pairs. Timing comparison.
8. **Visualizations**: S-curve (probability of becoming candidate vs. Jaccard), scaling plot, example duplicate groups.

**Key considerations**:
- Texts are short (median 37 words) so shingle sets are small
- MIND articles come from one platform, so true near-duplicates may be rare at J >= 0.5
- Try `char` shingles with k=5 if word shingles find too few duplicates
- The sparse exact method may be faster than MinHash+LSH at this scale (see README notes)
- Report the threshold chosen and why

**Formulas**:
- Jaccard similarity: `J(A,B) = |A ∩ B| / |A ∪ B|`
- MinHash: `P(h(A) = h(B)) = J(A,B)`
- LSH candidate probability: `P(candidate) = 1 - (1 - s^r)^b` where s=Jaccard, r=rows, b=bands

---

### Module 3: Data Stream Handling [TODO]

**Notebook**: `notebooks/Module_3_Stream_Handling.ipynb`
**Input**: `data/processed/click_stream.parquet` (8.5M events)
**Output**: `results/stream_metrics.json`, reservoir sample, Bloom filter stats

**What it must do**:
1. **Reservoir Sampling**: Maintain a fixed-size uniform random sample (default size=10,000) of the click stream in a single pass. Algorithm R: for the i-th item (i > k), replace a random element with probability k/i.
2. **Bloom Filter**: Track which news_ids have been seen in the stream. Use a bit array of `m=2^20` bits with `k=7` hash functions. As each event arrives, insert the news_id.
3. **Evaluation**:
   - Verify reservoir sample is approximately uniform (compare category distribution of sample vs. full stream)
   - Measure observed false-positive rate of Bloom filter vs. theoretical: `p ≈ (1 - e^(-kn/m))^k`
4. **Visualizations**: FP rate over time, sample vs. population distributions

**Key implementation details**:
- Replay `click_stream.parquet` row by row in time order (already sorted)
- Bloom filter uses multiple hash functions derived from two base hashes (double hashing)
- No external streaming framework needed — just iterate through the DataFrame

---

### Module 4: Topic Grouping [TODO]

**Notebook**: `notebooks/Module_4_Topic_Grouping.ipynb`
**Input**: `data/processed/news_clean.parquet`, `data/processed/term_counts.parquet`
**Output**: `results/topic_clusters.parquet`, `results/topic_metrics.json`

**What it must do**:
1. **TF-IDF Vectorization**: Convert cleaned text to TF-IDF vectors using scikit-learn's `TfidfVectorizer`. Stopwords will be naturally downweighted by IDF.
2. **K-Means Clustering**: Cluster articles into k topics. Try different values of k (e.g., 15, 20, 30, 50).
3. **Hierarchical Clustering**: Apply agglomerative clustering (on a sample if full corpus is too large) to compare with k-means.
4. **Evaluation**:
   - Internal: silhouette score, inertia/elbow plot
   - External: cluster purity, NMI, ARI against MIND's 18 category labels and 270 subcategory labels
5. **Visualizations**: Elbow plot, silhouette plot, cluster word clouds, cluster-category confusion matrix

**Key considerations**:
- Use `subcategory` for finer-grained evaluation (18 categories may be too coarse)
- Dimensionality reduction (TruncatedSVD/PCA) before clustering for speed
- Hierarchical clustering may need a sample (65K articles is large for full dendrogram)

---

### Module 5: Pattern Discovery [TODO]

**Notebook**: `notebooks/Module_5_Pattern_Discovery.ipynb`
**Input**: `data/processed/click_histories.parquet`, topic clusters from Module 4
**Output**: `results/frequent_itemsets.json`, `results/association_rules.json`, `results/pattern_metrics.json`

**What it must do**:
1. **Basket construction**: Each user's click history becomes a basket of topic IDs (from Module 4 clusters) or subcategories. Using 18 categories is too coarse — use subcategories (270) or cluster IDs.
2. **A-Priori Algorithm**: Find frequent itemsets at various support thresholds. Exploit the downward-closure property (every subset of a frequent set is frequent).
3. **PCY Algorithm**: Hash-based optimization of A-Priori — use a hash table in pass 1 to prune infrequent pairs in pass 2.
4. **SON Algorithm**: Partition-based approach for data that doesn't fit in memory (divide baskets into chunks, find local frequent sets, then verify globally).
5. **Association Rules**: From frequent itemsets, derive rules with confidence and lift metrics.
6. **Evaluation**: Report itemsets and rules at multiple support/confidence thresholds.

**Key considerations**:
- With 270 subcategories, baskets are more meaningful than with 18 categories
- Median user has 15 clicks → baskets are small but should work
- Report support, confidence, and lift for top rules

---

### Module 6: Story Ranking [TODO]

**Notebook**: `notebooks/Module_6_Story_Ranking.ipynb`
**Input**: `data/processed/click_histories.parquet`, `data/processed/sessions.parquet`
**Output**: `results/pagerank_scores.parquet`, `results/ranking_metrics.json`

**What it must do**:
1. **Build article graph**: Connect articles that are co-clicked. Use a **directed** graph (edge A→B when a reader clicked B after A in their history) rather than undirected, because undirected PageRank mostly reproduces popularity (degree ≈ PageRank).
2. **PageRank**: Compute importance scores using the power iteration method. Parameters: damping factor (default 0.85), convergence threshold.
3. **Comparison**: Compare PageRank ranking against simple popularity (most-clicked articles). Measure overlap at top-k.
4. **Visualizations**: Top-ranked stories, PageRank vs. popularity scatter, convergence plot.

**Key considerations**:
- Only 27.9% of impressions have 2+ clicks → co-click graph from same impression will be sparse
- Use click histories (sequential clicks) for directed edges instead
- Report whether PageRank adds information beyond raw popularity

---

### Module 7: Recommendation [TODO]

**Notebook**: `notebooks/Module_7_Recommendation.ipynb`
**Input**: `data/processed/news_clean.parquet`, `data/processed/click_histories.parquet`, `data/processed/sessions.parquet`
**Output**: `results/recommendation_metrics.json`, `results/recommendations_sample.json`

**What it must do**:
1. **Content-Based Filtering**: Represent articles as TF-IDF vectors. For each user, build a profile from their clicked articles. Score candidates by cosine similarity to the user profile.
2. **Item-Based Collaborative Filtering**: Build an item-item similarity matrix from the user-item click matrix. For each user, recommend items similar to their past clicks, weighted by similarity.
3. **Evaluation**: Use MIND's dev impressions as held-out test data. Each impression has shown articles with click/no-click labels. Rank candidates and measure:
   - AUC (Area Under ROC Curve)
   - MRR (Mean Reciprocal Rank)
   - nDCG@5 and nDCG@10
   These are the standard MIND benchmark metrics.
4. **Comparison**: Content-based vs. collaborative vs. popularity baseline.

**Key considerations**:
- Train on train split behaviors, evaluate on dev split
- MIND dev impressions already have held-out click labels
- Sparse click matrix (94K users x 65K articles) — use sparse matrices
- Cold-start users (short histories) will be harder to recommend for

---

### Module 8: Reader & Editor Application [TODO]

**Location**: `Module_8_Streamlit_App/`
**Input**: Everything in `results/`
**Output**: Interactive Streamlit web application

**What it must do**:
1. **Reader View**:
   - Browse a duplicate-free news feed (duplicates removed using Module 2 groups)
   - View articles grouped by discovered topics (Module 4)
   - See ranked top stories (Module 6 PageRank scores)
   - Get personalized recommendations (Module 7) — select a MIND user_id from dropdown (no login/auth)
2. **Editor View**:
   - Inspect duplicate groups (which articles are near-duplicates)
   - View topic trends (which topics are popular)
   - See association rules (which topics are read together)
3. **Implementation**: Lightweight Streamlit app that reads parquet/json files from `results/`

**Key considerations**:
- Pick user from dropdown instead of authentication (per proposal scope)
- App is a demonstration layer, not a production service
- Should display evaluation metrics from each module

---

## 6. Tools and Technologies

| Category | Tools |
|----------|-------|
| Language | Python 3 |
| Notebooks | Jupyter / VS Code |
| Data handling | pandas, NumPy, PyArrow |
| Processing | MapReduce (custom), multiprocessing |
| Text & ML | scikit-learn (TF-IDF, clustering) |
| Similarity | scipy (sparse matrices, connected components) |
| Visualization | matplotlib |
| App | Streamlit |
| Version control | Git |

---

## 7. Evaluation Plan

Each module has specific metrics to report:

| Module | Metrics |
|--------|---------|
| 1 Data Prep | Dataset statistics (articles, users, vocabulary, etc.) |
| 2 Duplicate Detection | Precision, recall, F1 vs. exact baseline; runtime comparison (LSH vs. brute-force vs. sparse) |
| 3 Stream Handling | Bloom filter: observed vs. theoretical FP rate; Reservoir: sample uniformity (KL divergence or chi-squared) |
| 4 Topic Grouping | Internal: silhouette, inertia; External: purity, NMI, ARI vs. MIND categories |
| 5 Pattern Discovery | Frequent itemsets count at various support thresholds; top association rules with support/confidence/lift |
| 6 Story Ranking | PageRank vs. popularity overlap at top-k; graph statistics |
| 7 Recommendation | AUC, MRR, nDCG@5, nDCG@10 on MIND dev impressions |
| 8 App | Functional demo with all features working |

---

## 8. Progress Tracker

| Module | Status | Notebook | Notes |
|--------|--------|----------|-------|
| 1 Data Preparation | COMPLETED | notebooks/Module_1_Data_Preparation.ipynb | All 5 parquets saved, metrics exported |
| 2 Duplicate Detection | COMPLETED | notebooks/Module_2_Duplicate_Detection.ipynb | 33,123 pairs, 1,219 groups, LSH F1=0.97 |
| 3 Stream Handling | TODO | — | |
| 4 Topic Grouping | TODO | — | |
| 5 Pattern Discovery | TODO | — | Depends on Module 4 clusters |
| 6 Story Ranking | TODO | — | |
| 7 Recommendation | TODO | — | |
| 8 Streamlit App | TODO | — | Depends on all other modules |

---

## 9. Important Design Decisions

1. **Working in Jupyter notebooks** (.ipynb) instead of .py scripts — each module is a self-contained notebook with explanations, visualizations, and code.

2. **PageRank graph should be directed** — undirected co-click graph makes PageRank approximate degree centrality (just popularity). Use directed edges: A→B means someone clicked B after A.

3. **Use subcategories (270) for pattern mining**, not categories (18) — 18 categories are too coarse for meaningful association rules.

4. **Duplicate detection threshold may need tuning** — MIND articles are from one platform with short texts, so near-duplicates at J >= 0.5 may be rare. Try char shingles or lower threshold if needed.

5. **Recommender evaluation uses MIND's own dev impressions** — these have held-out click labels, making results comparable to the MIND paper benchmarks.

6. **No authentication** — the app uses a dropdown to select MIND user IDs instead of login.

---

## 10. References

1. R. Agrawal and R. Srikant, "Fast algorithms for mining association rules," VLDB 1994.
2. B. H. Bloom, "Space/time trade-offs in hash coding with allowable errors," CACM 1970.
3. A. Z. Broder, "On the resemblance and containment of documents," IEEE Compression 1997.
4. J. Dean and S. Ghemawat, "MapReduce: Simplified data processing on large clusters," OSDI 2004.
5. J. Leskovec, A. Rajaraman, and J. D. Ullman, *Mining of Massive Datasets*, Cambridge UP.
6. L. Page, S. Brin, R. Motwani, and T. Winograd, "The PageRank citation ranking," Stanford 1999.
7. B. Sarwar et al., "Item-based collaborative filtering recommendation algorithms," WWW 2001.
8. F. Wu et al., "MIND: A large-scale dataset for news recommendation," ACL 2020.

# Guide: Movie Recommendation System on MovieLens 25M with scikit-learn

This walks through building a movie recommender on `ml-25m/` using only
`pandas`, `scipy`, and `scikit-learn`. Each section below maps to one (or a
few) notebook cells — copy the code blocks in order.

**Dataset** (from `ml-25m/README.txt`):

| file | rows | columns |
|---|---|---|
| `ratings.csv` | 25,000,095 | `userId, movieId, rating, timestamp` |
| `movies.csv` | 62,423 | `movieId, title, genres` |
| `tags.csv` / `links.csv` / `genome-*.csv` | — | not used here |

**Approach** — three complementary scikit-learn models, combined into one
`recommend_for_user()`:

1. **`TruncatedSVD`** on the sparse user×movie matrix — matrix-factorization
   collaborative filtering, predicts a rating for any (user, movie) pair.
2. **`NearestNeighbors`** (cosine) on the same matrix — item-based "more
   like this".
3. **`TfidfVectorizer`** on genres — content-based fallback for cold-start
   movies with no ratings yet.

> **Scale note:** 162,541 users × 62,423 movies is far too big to hold as a
> dense matrix (~80B cells). Everything below uses `scipy.sparse`, plus a
> ratings-count filter (step 3) to keep training time reasonable on a
> laptop. Loosen/remove that filter once you move to a bigger machine.

---

## 0. Environment

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
jupyter lab
```

`requirements.txt` (already in repo root): `pandas`, `numpy`, `scipy`,
`scikit-learn`, `matplotlib`, `seaborn`, `joblib`, `jupyterlab`.

```python
import time
import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.metrics.pairwise import cosine_similarity
import joblib

DATA_DIR = "ml-25m"
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
```

---

## 1. Load the data

Only `ratings.csv` and `movies.csv` are needed. Explicit dtypes keep the
25M-row `ratings.csv` (~650 MB on disk) around 400–500 MB in memory instead
of the ~1.5 GB pandas' default `int64`/`float64` inference would use.

```python
ratings = pd.read_csv(
    f"{DATA_DIR}/ratings.csv",
    dtype={"userId": "int32", "movieId": "int32", "rating": "float32"},
    usecols=["userId", "movieId", "rating"],  # drop timestamp, unused here
)

movies = pd.read_csv(f"{DATA_DIR}/movies.csv")

print(ratings.shape, movies.shape)
ratings.head()
```

---

## 2. Quick EDA

Check the rating scale and how skewed activity is across users/movies — a
long tail is *why* we filter in step 3.

```python
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

ratings["rating"].value_counts().sort_index().plot(kind="bar", ax=axes[0], title="Rating distribution")

ratings.groupby("userId").size().clip(upper=500).hist(bins=50, ax=axes[1])
axes[1].set_title("Ratings per user (clipped at 500)")

ratings.groupby("movieId").size().clip(upper=1000).hist(bins=50, ax=axes[2])
axes[2].set_title("Ratings per movie (clipped at 1000)")

plt.tight_layout()
plt.show()

n_users = ratings["userId"].nunique()
n_movies = ratings["movieId"].nunique()
sparsity = 1 - len(ratings) / (n_users * n_movies)
print(f"{n_users:,} users, {n_movies:,} movies, sparsity = {sparsity:.4%}")
```

---

## 3. Filter to reduce sparsity

99.7%+ sparsity makes both SVD and k-NN slow and noisy. Keep only
movies/users with a minimum rating count. Filtering users can drop some
movies below the threshold again (and vice versa), so filter in two passes.

```python
MIN_MOVIE_RATINGS = 50
MIN_USER_RATINGS = 50

def filter_ratings(df, min_movie=MIN_MOVIE_RATINGS, min_user=MIN_USER_RATINGS, passes=2):
    for _ in range(passes):
        movie_counts = df["movieId"].value_counts()
        df = df[df["movieId"].isin(movie_counts[movie_counts >= min_movie].index)]
        user_counts = df["userId"].value_counts()
        df = df[df["userId"].isin(user_counts[user_counts >= min_user].index)]
    return df

ratings_f = filter_ratings(ratings)
print(f"kept {len(ratings_f):,} / {len(ratings):,} ratings "
      f"({ratings_f['userId'].nunique():,} users, {ratings_f['movieId'].nunique():,} movies)")
```

Tune `MIN_MOVIE_RATINGS` / `MIN_USER_RATINGS` down for more coverage
(slower) or up for a faster demo.

### 3.1 Visualize what the filter did

Two panels: how much of the ratings/users/movies survived filtering
overall, and — more usefully — *where* the cut lands on the per-movie
rating-count distribution, so `MIN_MOVIE_RATINGS` isn't just a number you
picked blind.

```python
fig, (ax_retain, ax_hist) = plt.subplots(1, 2, figsize=(13, 4.5))

INK = "#0b0b0b"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
BLUE = "#2a78d6"

for ax in (ax_retain, ax_hist):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(BASELINE)
    ax.tick_params(colors=MUTED, labelcolor=MUTED)

# --- Panel 1: % of ratings / users / movies retained after filtering -------
retained_pct = {
    "Movies": ratings_f["movieId"].nunique() / ratings["movieId"].nunique() * 100,
    "Users": ratings_f["userId"].nunique() / ratings["userId"].nunique() * 100,
    "Ratings": len(ratings_f) / len(ratings) * 100,
}
labels = list(retained_pct.keys())
values = list(retained_pct.values())

bars = ax_retain.barh(labels, values, color=BLUE, height=0.55, zorder=3)
ax_retain.set_xlim(0, 100)
ax_retain.set_xlabel("% retained after filtering")
ax_retain.set_title("Cell 3 result: what survived filtering", color=INK, loc="left")
ax_retain.xaxis.grid(True, color=GRID, linewidth=1, zorder=0)
ax_retain.set_axisbelow(True)

for bar, v in zip(bars, values):
    ax_retain.text(v + 1.5, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%",
                    va="center", ha="left", color=INK, fontsize=10)

# --- Panel 2: per-movie rating-count distribution, threshold marked -------
movie_counts_all = ratings["movieId"].value_counts().to_numpy()
bins = np.logspace(0, np.log10(movie_counts_all.max()), 40)
counts, edges = np.histogram(movie_counts_all, bins=bins)
colors = [MUTED if e < MIN_MOVIE_RATINGS else BLUE for e in edges[:-1]]

ax_hist.bar(edges[:-1], counts, width=np.diff(edges), align="edge",
            color=colors, zorder=3)
ax_hist.set_xscale("log")
ax_hist.set_xlabel("ratings per movie (log scale)")
ax_hist.set_ylabel("number of movies")
ax_hist.set_title("Where MIN_MOVIE_RATINGS cuts the tail", color=INK, loc="left")
ax_hist.yaxis.grid(True, color=GRID, linewidth=1, zorder=0)
ax_hist.set_axisbelow(True)

ax_hist.axvline(MIN_MOVIE_RATINGS, color=INK, linestyle="--", linewidth=1, zorder=4)
ax_hist.annotate(f"MIN_MOVIE_RATINGS = {MIN_MOVIE_RATINGS}",
                  xy=(MIN_MOVIE_RATINGS, ax_hist.get_ylim()[1]),
                  xytext=(6, -4), textcoords="offset points",
                  ha="left", va="top", color=INK, fontsize=9)

legend_handles = [
    plt.Rectangle((0, 0), 1, 1, color=MUTED, label="dropped (< threshold)"),
    plt.Rectangle((0, 0), 1, 1, color=BLUE, label="kept (≥ threshold)"),
]
ax_hist.legend(handles=legend_handles, frameon=False, loc="upper right", labelcolor=MUTED)

plt.tight_layout()
plt.show()
```

Read it as: the left panel is the headline ("we kept X% of ratings using
Y% of movies and Z% of users" — collaborative filtering leans on exactly
this kind of concentration), and the right panel shows *why* — the vast
majority of movies sit in the thin, muted-gray long tail well left of the
dashed threshold line, which is what filtering strips out before the
sparse matrix gets built in cell 4.

---

## 4. Encode ids and build the sparse user×movie matrix

`TruncatedSVD` and `NearestNeighbors` need contiguous integer indices, not
raw `userId`/`movieId`. Factorize them and keep the mapping (needed later
to translate predictions back to titles).

```python
user_cat = pd.Categorical(ratings_f["userId"])
movie_cat = pd.Categorical(ratings_f["movieId"])

ratings_f = ratings_f.assign(
    user_idx=user_cat.codes.astype("int32"),
    movie_idx=movie_cat.codes.astype("int32"),
)

user_ids = user_cat.categories.to_numpy()     # user_idx -> userId
movie_ids = movie_cat.categories.to_numpy()   # movie_idx -> movieId

n_users, n_movies = len(user_ids), len(movie_ids)
print(f"matrix shape: {n_users:,} x {n_movies:,}")

movie_titles = movies.set_index("movieId")["title"]
idx_to_title = {i: movie_titles.get(mid, "Unknown") for i, mid in enumerate(movie_ids)}
title_to_idx = {t: i for i, t in idx_to_title.items()}
```

---

## 5. Train / test split

Hold out 20% of the *ratings* (not users/movies) to evaluate rating
prediction — standard for offline recommender evaluation.

```python
train_df, test_df = train_test_split(
    ratings_f, test_size=0.2, random_state=RANDOM_STATE
)
print(f"train: {len(train_df):,}  test: {len(test_df):,}")
```

---

## 6. Model 1 — Matrix factorization with `TruncatedSVD`

Raw ratings can't be dropped into `TruncatedSVD` as-is: unrated (user,
movie) pairs are stored as `0` in the sparse matrix, but `0` isn't a
meaningful rating — it would bias every prediction toward "unrated". Fix:
work with **residuals from each movie's average rating**.

1. Compute each movie's mean rating on the *training* set.
2. Store `rating - movie_mean` in the sparse matrix (an "unrated" `0` then
   means "about average for this movie", not "0 stars").
3. `TruncatedSVD` factorizes that residual matrix into `k` latent factors.
4. Predict: `user_factors · movie_factors + movie_mean`.

This is a lightweight version of the bias-aware matrix factorization used
by classic CF systems (the "Simon Funk" SVD from the Netflix Prize).

```python
global_mean = train_df["rating"].mean()
movie_mean = train_df.groupby("movie_idx")["rating"].mean()
movie_mean_arr = np.full(n_movies, global_mean, dtype="float32")
movie_mean_arr[movie_mean.index.to_numpy()] = movie_mean.to_numpy()

residual = (train_df["rating"] - train_df["movie_idx"].map(movie_mean)).astype("float32")

train_matrix = sp.csr_matrix(
    (residual, (train_df["user_idx"], train_df["movie_idx"])),
    shape=(n_users, n_movies),
)
print(f"train_matrix: {train_matrix.shape}, nnz={train_matrix.nnz:,}")
```

```python
N_COMPONENTS = 50

svd = TruncatedSVD(n_components=N_COMPONENTS, random_state=RANDOM_STATE)
t0 = time.time()
user_factors = svd.fit_transform(train_matrix)   # (n_users, k)
movie_factors = svd.components_                  # (k, n_movies)
print(f"fit in {time.time() - t0:.1f}s, explained variance ratio: {svd.explained_variance_ratio_.sum():.3f}")
```

```python
def predict_ratings(user_idx, movie_idx):
    """Vectorized prediction for parallel arrays of user_idx / movie_idx."""
    scores = np.einsum("ij,ij->i", user_factors[user_idx], movie_factors[:, movie_idx].T)
    scores = scores + movie_mean_arr[movie_idx]
    return np.clip(scores, 0.5, 5.0)

test_pred = predict_ratings(test_df["user_idx"].to_numpy(), test_df["movie_idx"].to_numpy())
test_true = test_df["rating"].to_numpy()

rmse = np.sqrt(mean_squared_error(test_true, test_pred))
mae = mean_absolute_error(test_true, test_pred)
baseline_rmse = np.sqrt(mean_squared_error(test_true, movie_mean_arr[test_df["movie_idx"]]))

print(f"SVD  RMSE: {rmse:.4f}  MAE: {mae:.4f}")
print(f"movie-average baseline RMSE: {baseline_rmse:.4f}  (SVD should beat this)")
```

`n_components` is the main knob: more latent factors fit training data
more closely but overfit sooner. Re-run with `N_COMPONENTS` in
`[10, 20, 50, 100, 200]` and plot test RMSE vs. `n_components` to pick a
value.

---

## 7. Model 2 — Item-based k-NN ("more like this")

Fit `NearestNeighbors` with cosine distance directly on item vectors — each
movie is a column of raw ratings across users.

```python
raw_matrix = sp.csr_matrix(
    (train_df["rating"], (train_df["user_idx"], train_df["movie_idx"])),
    shape=(n_users, n_movies),
)
item_matrix = raw_matrix.T.tocsr()  # rows = movies, cols = users

item_knn = NearestNeighbors(metric="cosine", algorithm="brute")
item_knn.fit(item_matrix)

def similar_movies(title, n=10):
    if title not in title_to_idx:
        raise ValueError(f"{title!r} not found (or filtered out) — check movies.csv for the exact title")
    idx = title_to_idx[title]
    distances, indices = item_knn.kneighbors(item_matrix[idx], n_neighbors=n + 1)
    return [
        (idx_to_title[i], 1 - d)  # cosine similarity = 1 - cosine distance
        for d, i in zip(distances[0], indices[0])
        if i != idx
    ]

similar_movies("Toy Story (1995)")
```

---

## 8. Model 3 — Content-based fallback (genres)

Collaborative filtering can't recommend a movie nobody has rated yet
(cold-start). `TfidfVectorizer` on the pipe-separated genre string gives a
rating-free similarity signal that still works for brand-new movies.

```python
movies_f = movies[movies["movieId"].isin(movie_ids)].copy()
movies_f["genre_text"] = movies_f["genres"].str.replace("|", " ", regex=False)

tfidf = TfidfVectorizer()
genre_matrix = tfidf.fit_transform(movies_f["genre_text"])

movies_f = movies_f.reset_index(drop=True)
title_to_row = pd.Series(movies_f.index, index=movies_f["title"])

def similar_by_genre(title, n=10):
    row = title_to_row[title]
    sims = cosine_similarity(genre_matrix[row], genre_matrix).ravel()
    top = [i for i in sims.argsort()[::-1] if i != row][:n]
    return list(zip(movies_f["title"].iloc[top], sims[top]))

similar_by_genre("Toy Story (1995)")
```

---

## 9. Putting it together — recommendations for a user

Score every movie an existing user hasn't rated with the SVD model and
return the top N. For a brand-new user with no ratings, pure collaborative
filtering has nothing to go on — fall back to popularity or to
`similar_by_genre` on a movie they say they like.

```python
def recommend_for_user(user_id, n=10):
    if user_id not in user_ids:
        raise ValueError(f"userId {user_id} not in the filtered training data")

    u_idx = np.searchsorted(user_ids, user_id)
    scores = user_factors[u_idx] @ movie_factors + movie_mean_arr

    seen = set(ratings_f.loc[ratings_f["user_idx"] == u_idx, "movie_idx"])
    order = np.argsort(scores)[::-1]
    return [(idx_to_title[i], float(scores[i])) for i in order if i not in seen][:n]

recommend_for_user(int(user_ids[0]))
```

---

## 10. Persist the trained artifacts

Save everything `recommend_for_user` / `similar_movies` need so a serving
script doesn't have to retrain from scratch.

```python
import os
os.makedirs("artifacts", exist_ok=True)

joblib.dump(svd, "artifacts/svd_model.joblib")
joblib.dump(item_knn, "artifacts/item_knn.joblib")
joblib.dump(tfidf, "artifacts/tfidf_genres.joblib")
joblib.dump(
    {
        "user_factors": user_factors,
        "movie_factors": movie_factors,
        "movie_mean_arr": movie_mean_arr,
        "user_ids": user_ids,
        "movie_ids": movie_ids,
        "idx_to_title": idx_to_title,
        "title_to_idx": title_to_idx,
    },
    "artifacts/lookup_tables.joblib",
)
print("saved to ./artifacts")
```

---

## 11. Testing & evaluating the model

Step 6's RMSE only checks whether predicted *star ratings* are close to
actual ones. It says nothing about whether the **top-N list you'd actually
show a user** is good, or whether the model just recommends the same
handful of popular movies to everyone. Test at three levels: ranking
quality, coverage, and basic correctness/regression checks.

### 11.1 Ranking quality — Precision@K / Recall@K / Hit Rate@K

Treat a test-set rating ≥ 4.0 as "the user liked this movie". For each
user, check how many of your top-K recommendations land in their liked set.

**Important**: exclude only *train*-seen movies when generating
recommendations here (not train+test as `recommend_for_user` does in step
9) — otherwise you'd exclude the very test items you're trying to predict.

```python
K = 10
LIKE_THRESHOLD = 4.0

seen_by_user = train_df.groupby("user_idx")["movie_idx"].apply(set)
test_liked = test_df[test_df["rating"] >= LIKE_THRESHOLD]
relevant_by_user = test_liked.groupby("user_idx")["movie_idx"].apply(set)

rng = np.random.default_rng(RANDOM_STATE)
eval_users = relevant_by_user.index.to_numpy()
sample_users = rng.choice(eval_users, size=min(2000, len(eval_users)), replace=False)

precisions, recalls, hits = [], [], []

for u in sample_users:
    scores = user_factors[u] @ movie_factors + movie_mean_arr
    seen = seen_by_user.get(u, set())
    order = np.argsort(scores)[::-1]
    top_k = [i for i in order if i not in seen][:K]

    relevant = relevant_by_user[u]
    hit_set = set(top_k) & relevant

    precisions.append(len(hit_set) / K)
    recalls.append(len(hit_set) / len(relevant))
    hits.append(1 if hit_set else 0)

print(f"Precision@{K}: {np.mean(precisions):.4f}")
print(f"Recall@{K}:    {np.mean(recalls):.4f}")
print(f"Hit Rate@{K}:  {np.mean(hits):.4f}")
```

Sampling 2,000 users keeps this fast; use the full `eval_users` for a final
number once you're happy with the approach. These numbers only mean
something *relative to each other* (e.g. across `N_COMPONENTS` values) —
don't expect Precision@10 anywhere near 1.0; even strong recommenders
typically land in the 0.05–0.3 range on sparse implicit-ish data like this.

### 11.1b Is the model beating a trivial baseline?

The numbers in 11.1 don't mean anything in isolation — a model that just
recommends whatever's globally popular to *everyone* can post a
surprisingly non-terrible Precision/Hit-Rate, since popular movies are
popular precisely because lots of people like them. Run the identical
Precision@K/Recall@K/Hit-Rate@K eval for a "top-N most-rated movies,
no personalization at all" baseline on the same sampled users, and compare
directly — this is the real test of whether `TruncatedSVD`'s latent
factors are earning their complexity.

```python
movie_popularity = train_df["movie_idx"].value_counts()
top_popular = movie_popularity.index.to_numpy()  # most-rated movie_idx first

pop_precisions, pop_recalls, pop_hits = [], [], []

for u in sample_users:
    seen = seen_by_user.get(u, set())
    top_k = [m for m in top_popular if m not in seen][:K]

    relevant = relevant_by_user[u]
    hit_set = set(top_k) & relevant

    pop_precisions.append(len(hit_set) / K)
    pop_recalls.append(len(hit_set) / len(relevant))
    pop_hits.append(1 if hit_set else 0)

print(f"{'metric':<10}{'SVD':>10}{'Popularity':>14}{'lift':>10}")
for name, svd_vals, pop_vals in [
    ("Precision", precisions, pop_precisions),
    ("Recall", recalls, pop_recalls),
    ("HitRate", hits, pop_hits),
]:
    svd_mean, pop_mean = np.mean(svd_vals), np.mean(pop_vals)
    lift = (svd_mean - pop_mean) / pop_mean * 100 if pop_mean else float("nan")
    print(f"{name:<10}{svd_mean:>10.4f}{pop_mean:>14.4f}{lift:>9.1f}%")
```

Read the `lift` column as "% better than just recommending whatever's
popular." A clearly positive lift across all three metrics means the
model is genuinely personalizing; numbers close to 0% (or negative) mean
`TruncatedSVD` isn't adding much over the trivial baseline yet — usually
fixed by raising `N_COMPONENTS`, loosening the `MIN_*_RATINGS` filters
from step 3, or checking that `movie_mean_arr` isn't dominating the score
in `predict_ratings`/`recommend_for_user` (a sign of that: the popularity
baseline's own coverage — see 11.2 — will be tiny by definition, at most
`K / n_movies`; if the SVD model's coverage is *also* close to that,
it's effectively behaving like the popularity baseline in disguise).

### 11.1c Sweeping `N_COMPONENTS`

Refit the SVD at a few different `N_COMPONENTS` values, and for each one
record both **explained variance** (cell 6b's diagnostic) and the
**popularity lift** (11.1b) on the same `sample_users` / popularity
baseline computed once above. This answers two questions at once: does
more capacity actually translate into beating the popularity baseline, or
does explained variance climb while lift stays negative — the signature
of the zero-filled-matrix limitation described in 11.1b, not just
under-parameterization.

> Refits the model 5 times over the full filtered training matrix — expect
> this cell to take several times as long as cell 6b alone.

```python
CANDIDATE_COMPONENTS = [10, 20, 50, 100, 200]
pop_precision_mean = np.mean(pop_precisions)
pop_hit_mean = np.mean(pop_hits)

sweep_rows = []
for k in CANDIDATE_COMPONENTS:
    svd_k = TruncatedSVD(n_components=k, random_state=RANDOM_STATE)
    uf_k = svd_k.fit_transform(train_matrix)
    mf_k = svd_k.components_
    explained = svd_k.explained_variance_ratio_.sum()

    precisions_k, recalls_k, hits_k = [], [], []
    for u in sample_users:
        scores = uf_k[u] @ mf_k + movie_mean_arr
        seen = seen_by_user.get(u, set())
        order = np.argsort(scores)[::-1]
        top_k = [i for i in order if i not in seen][:K]
        relevant = relevant_by_user[u]
        hit_set = set(top_k) & relevant
        precisions_k.append(len(hit_set) / K)
        recalls_k.append(len(hit_set) / len(relevant))
        hits_k.append(1 if hit_set else 0)

    prec_mean, hit_mean = np.mean(precisions_k), np.mean(hits_k)
    sweep_rows.append({
        "n_components": k,
        "explained_variance": explained,
        "precision@10": prec_mean,
        "recall@10": np.mean(recalls_k),
        "hit_rate@10": hit_mean,
        "precision_lift_%": (prec_mean - pop_precision_mean) / pop_precision_mean * 100,
        "hit_rate_lift_%": (hit_mean - pop_hit_mean) / pop_hit_mean * 100,
    })

sweep_df = pd.DataFrame(sweep_rows)
sweep_df
```

```python
fig, (ax_var, ax_lift) = plt.subplots(1, 2, figsize=(13, 4.5))

INK, MUTED, GRID, BASELINE = "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"

for ax in (ax_var, ax_lift):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(BASELINE)
    ax.tick_params(colors=MUTED, labelcolor=MUTED)
    ax.xaxis.grid(True, color=GRID, linewidth=1, zorder=0)
    ax.set_axisbelow(True)
    ax.axvline(50, color=MUTED, linestyle=":", linewidth=1, zorder=2)

ax_var.plot(sweep_df["n_components"], sweep_df["explained_variance"],
            color=BLUE, marker="o", zorder=3)
ax_var.set_xlabel("N_COMPONENTS")
ax_var.set_ylabel("explained variance ratio")
ax_var.set_title("Does more capacity explain more variance?", color=INK, loc="left")

ax_lift.plot(sweep_df["n_components"], sweep_df["precision_lift_%"],
             color=BLUE, marker="o", label="Precision@10 lift", zorder=3)
ax_lift.plot(sweep_df["n_components"], sweep_df["hit_rate_lift_%"],
             color=ORANGE, marker="o", label="Hit Rate@10 lift", zorder=3)
ax_lift.axhline(0, color=INK, linestyle="--", linewidth=1, zorder=2)
ax_lift.annotate("breaks even with popularity baseline",
                  xy=(sweep_df["n_components"].iloc[0], 0),
                  xytext=(0, 6), textcoords="offset points",
                  color=MUTED, fontsize=9)
ax_lift.set_xlabel("N_COMPONENTS")
ax_lift.set_ylabel("% lift over popularity baseline")
ax_lift.set_title("Does it ever beat popularity?", color=INK, loc="left")
ax_lift.legend(frameon=False, loc="best", labelcolor=MUTED)

plt.tight_layout()
plt.show()
```

How to read it: the dotted vertical line marks `N_COMPONENTS=50` (what
cells 6b/11.1/11.1b already used), so you can see where your existing
result sits on both curves. If the lift lines cross above 0% at some `k`,
that's your new `N_COMPONENTS` — refit cell 6b with it and re-run 9–11.
If explained variance keeps climbing but both lift lines stay flat or
negative across the whole sweep, more components alone won't fix it — that
points at the zero-filled-matrix issue in 11.1b instead, and a popularity
blend in `recommend_for_user` is the more direct fix.

### 11.2 Catalog coverage — is it just recommending the same movies to everyone?

Low-rank SVD with too few components tends to collapse toward recommending
whatever's globally popular, regardless of user. Coverage catches that:

```python
all_recommended = set()
for u in sample_users:
    scores = user_factors[u] @ movie_factors + movie_mean_arr
    seen = seen_by_user.get(u, set())
    order = np.argsort(scores)[::-1]
    all_recommended.update([i for i in order if i not in seen][:K])

coverage = len(all_recommended) / n_movies
print(f"catalog coverage @ {K}: {coverage:.2%} of {n_movies:,} movies "
      f"(from {len(sample_users):,} users)")
```

If this number is tiny relative to `len(sample_users) * K`, the model is
funneling everyone toward a small set of blockbusters — try raising
`N_COMPONENTS` or check `movie_mean` isn't dominating the signal.

### 11.3 Qualitative spot checks

Numbers can look fine while the recommendations are nonsense. Eyeball a
few known relationships — sequels, same franchise, same genre should
surface near the top:

```python
for title in ["Toy Story (1995)", "Star Wars: Episode IV - A New Hope (1977)"]:
    print(title)
    for t, s in similar_movies(title, n=5):
        print(f"   {s:.3f}  {t}")
    print()
```

### 11.4 Smoke tests / invariants

Cheap `assert`-based checks that catch regressions if you tweak the
pipeline later (filtering thresholds, `N_COMPONENTS`, etc.). Run as a
notebook cell now; move into `tests/test_recommender.py` with `pytest` once
this graduates out of the notebook.

```python
# recommend_for_user: right length, no duplicates, never recommends something already rated
recs = recommend_for_user(int(user_ids[0]), n=10)
rec_titles = [t for t, _ in recs]
assert len(recs) == 10
assert len(set(rec_titles)) == len(rec_titles)

u_idx0 = 0
already_seen_titles = {
    idx_to_title[i] for i in ratings_f.loc[ratings_f["user_idx"] == u_idx0, "movie_idx"]
}
assert not (set(rec_titles) & already_seen_titles)

# similar_movies: never returns the query movie itself, scores are valid cosine similarities
sims = similar_movies("Toy Story (1995)", n=5)
assert all(t != "Toy Story (1995)" for t, _ in sims)
assert all(-1.0 <= s <= 1.0 for _, s in sims)

# predict_ratings: always within the valid star range
sample_pred = predict_ratings(
    test_df["user_idx"].to_numpy()[:1000], test_df["movie_idx"].to_numpy()[:1000]
)
assert sample_pred.min() >= 0.5 and sample_pred.max() <= 5.0

print("smoke tests passed")
```

### 11.5 Before shipping

Everything above is *offline* evaluation — it tells you the model isn't
broken and is directionally better than the naive baseline, not that users
will actually click on its recommendations. Offline metrics on this kind
of data routinely fail to predict online engagement; treat Precision@K
improvements as "worth trying," not "guaranteed better," and validate with
an A/B test or holdout-cohort comparison once this is behind an API.

---

## 12. Where to go from here

- **Evaluate ranking quality, not just RMSE**: precision@k / recall@k on
  held-out "liked" movies (e.g. rating ≥ 4) usually matters more than RMSE
  for a recommender a user actually browses.
- **Tune `N_COMPONENTS`** and the `MIN_*_RATINGS` filters against a
  validation split instead of eyeballing them.
- **Loosen or remove the ratings-count filter** once you're off a laptop —
  the full 25M-row matrix is what you'd train on in a real pipeline.
- **scikit-learn's ceiling**: `TruncatedSVD` on a 0-filled matrix is a
  reasonable, dependency-light baseline, but purpose-built libraries
  (`implicit`, `LightFM`, Spark's ALS, or the `surprise` package) handle
  missing-vs-zero ratings and implicit feedback more rigorously — worth
  swapping in once this baseline works end-to-end.
- **MLOps**: given the repo's name, the natural next step is wrapping
  steps 1–10 into a scripted pipeline (e.g. `mlflow` for experiment
  tracking and a model registry) instead of a notebook, once the approach
  here is validated.

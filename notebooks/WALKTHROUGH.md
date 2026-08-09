# Cell-by-cell Walkthrough: `GUIDE.md`

This is a line-by-line explanation of every code cell in `GUIDE.md` — what
each statement does, mechanically, and why it's written that way. Read this
alongside `GUIDE.md` (which has the "why this approach" narrative) as you
type the cells into your notebook.

---

## Cell 0a — Imports & config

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

1. **`import time`** — used once, to time how long `TruncatedSVD.fit_transform` takes on 25M-scale data.
2. **`numpy` / `pandas` / `scipy.sparse`** — the three data-structure workhorses: `numpy` for arrays and vector math, `pandas` for the CSV/DataFrame handling, `scipy.sparse` for the user×movie matrix (a dense version would be ~80 billion cells — see the scale note in `GUIDE.md`).
3. **`matplotlib.pyplot`** — only for the EDA histograms in cell 2.
4. **The `sklearn.*` imports** — one per model/tool used later: `train_test_split` (cell 5), `TruncatedSVD` (cell 6, matrix factorization), `NearestNeighbors` (cell 7, item-based k-NN), `TfidfVectorizer` + `cosine_similarity` (cell 8, content-based), `mean_squared_error` / `mean_absolute_error` (cell 6, evaluation).
5. **`joblib`** — serializes trained models/arrays to disk (cell 10).
6. **`DATA_DIR = "ml-25m"`** — the dataset folder is assumed to sit next to the notebook; change this if you keep the notebook elsewhere.
7. **`RANDOM_STATE = 42`** — a fixed seed passed to every stochastic step (`train_test_split`, `TruncatedSVD`) so re-running the notebook reproduces the same numbers.
8. **`np.random.seed(RANDOM_STATE)`** — seeds NumPy's *global* random state too, as a belt-and-braces measure for anything that doesn't take an explicit `random_state` (e.g. `np.random.default_rng` calls later actually use their own seeded generator — see §11.1 below — but this line covers any bare `np.random.*` call).

---

## Cell 1 — Load the data

```python
ratings = pd.read_csv(
    f"{DATA_DIR}/ratings.csv",
    dtype={"userId": "int32", "movieId": "int32", "rating": "float32"},
    usecols=["userId", "movieId", "rating"],
)
movies = pd.read_csv(f"{DATA_DIR}/movies.csv")
```

1. **`pd.read_csv(f"{DATA_DIR}/ratings.csv", ...)`** — reads all 25,000,095 rows of `ratings.csv` into memory as one DataFrame.
2. **`dtype={...}`** — without this, pandas would infer `userId`/`movieId` as 64-bit ints and `rating` as 64-bit float, roughly doubling memory use for no benefit (`userId` maxes out at 162,541, which fits comfortably in 32 bits; ratings only need 0.5-increment precision, which `float32` handles fine). This is the difference between the file costing ~400–500 MB vs. ~1.5 GB in RAM.
3. **`usecols=["userId", "movieId", "rating"]`** — the file also has a `timestamp` column; since nothing downstream uses it, skipping it during the read (rather than loading then dropping) saves both time and memory.
4. **`movies = pd.read_csv(...)`** — loads the much smaller `movies.csv` (62,423 rows) with default dtypes — no memory pressure there, so no need to specify anything.
5. **`ratings.shape, movies.shape`** — printed just to sanity-check the row/column counts against the numbers in the README (25,000,095 × 3 and 62,423 × 3).

---

## Cell 2 — EDA

```python
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
ratings["rating"].value_counts().sort_index().plot(kind="bar", ax=axes[0], ...)
ratings.groupby("userId").size().clip(upper=500).hist(bins=50, ax=axes[1])
ratings.groupby("movieId").size().clip(upper=1000).hist(bins=50, ax=axes[2])
plt.tight_layout(); plt.show()

n_users = ratings["userId"].nunique()
n_movies = ratings["movieId"].nunique()
sparsity = 1 - len(ratings) / (n_users * n_movies)
```

1. **`plt.subplots(1, 3, ...)`** — sets up one figure with 3 side-by-side panels.
2. **Panel 1 — `ratings["rating"].value_counts().sort_index().plot(kind="bar", ...)`** — counts how many times each of the 10 possible star values (0.5, 1.0, …, 5.0) appears, sorts by the rating value (not by frequency) so the bar chart reads left-to-right from 0.5★ to 5★, and plots it. This is just a sanity check that ratings are in fact half-star increments from 0.5–5.0 as the README states.
3. **Panel 2 — `ratings.groupby("userId").size().clip(upper=500).hist(...)`** — `groupby("userId").size()` counts ratings per user; `.clip(upper=500)` caps any count above 500 down to 500 purely so a handful of extremely prolific users don't stretch the x-axis and flatten the rest of the histogram into invisibility; `.hist(bins=50)` draws the distribution.
4. **Panel 3** — identical idea, but per-movie (capped at 1000 instead of 500, since popular movies accumulate far more ratings than even the most active user gives out).
5. **`n_users`, `n_movies`** — distinct counts via `.nunique()`.
6. **`sparsity = 1 - len(ratings) / (n_users * n_movies)`** — `n_users * n_movies` is the size of the *full* user×movie grid; `len(ratings)` is how many cells actually have a rating. The ratio tells you what fraction of the grid is empty — this comes out to over 99.7%, which is the concrete justification for filtering in the next cell and for using sparse matrices throughout.

---

## Cell 3 — Filter to reduce sparsity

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
```

1. **`MIN_MOVIE_RATINGS`, `MIN_USER_RATINGS`** — thresholds: a movie needs at least 50 ratings, a user needs at least 50 ratings, to survive filtering. (These are the two knobs to turn if training is too slow or too sparse on your machine.)
2. **`for _ in range(passes):`** — runs the filter twice. This matters because filtering out low-count *users* can drop some *movies'* rating counts below the movie threshold (their only ratings came from users who just got removed), and vice versa. One pass isn't guaranteed to converge; two passes gets close enough for a demo (a fully rigorous version would loop until the counts stop changing).
3. **`movie_counts = df["movieId"].value_counts()`** — a `Series` mapping each `movieId` to how many times it appears in the current (possibly already-filtered) `df`.
4. **`df[df["movieId"].isin(movie_counts[movie_counts >= min_movie].index)]`** — `movie_counts[movie_counts >= min_movie]` keeps only the movie counts that clear the threshold; `.index` pulls out just the `movieId` values; `.isin(...)` builds a boolean mask over `df`; indexing `df` with that mask keeps only rows for movies that meet the threshold.
5. The next two lines do the identical operation for `userId`, operating on the already-movie-filtered `df` from the line above.
6. **`return df`** after `passes` rounds.
7. **`ratings_f = filter_ratings(ratings)`** — the filtered DataFrame all later cells build on top of. Everything from here on (the sparse matrix, the SVD, the k-NN model) only knows about this reduced set of users/movies — `ratings` (unfiltered) is not touched again.

---

## Cell 4 — Encode ids, build id↔index maps

```python
user_cat = pd.Categorical(ratings_f["userId"])
movie_cat = pd.Categorical(ratings_f["movieId"])

ratings_f = ratings_f.assign(
    user_idx=user_cat.codes.astype("int32"),
    movie_idx=movie_cat.codes.astype("int32"),
)

user_ids = user_cat.categories.to_numpy()
movie_ids = movie_cat.categories.to_numpy()
n_users, n_movies = len(user_ids), len(movie_ids)

movie_titles = movies.set_index("movieId")["title"]
idx_to_title = {i: movie_titles.get(mid, "Unknown") for i, mid in enumerate(movie_ids)}
title_to_idx = {t: i for i, t in idx_to_title.items()}
```

1. **`pd.Categorical(ratings_f["userId"])`** — real `userId` values are sparse integers like `3`, `260`, `162538` — not contiguous, not zero-based. `pd.Categorical` treats each distinct value as a "category" and internally assigns it a compact code `0, 1, 2, …, n_users-1`. Same for `movieId`.
2. **`.assign(user_idx=..., movie_idx=...)`** — adds two new integer columns to `ratings_f`: `user_idx`/`movie_idx`, the 0-based positions later used as matrix row/column indices. `user_cat.codes` is the array of assigned codes; `.astype("int32")` keeps memory down (same reasoning as cell 1).
3. **`user_ids = user_cat.categories.to_numpy()`** — the reverse lookup: `user_cat.categories` is the sorted array of distinct `userId` values in the order the codes were assigned, so `user_ids[k]` gives you back the real `userId` for `user_idx == k`. Same for `movie_ids`.
4. **`n_users, n_movies = len(user_ids), len(movie_ids)`** — these become the shape of every sparse matrix built in the rest of the notebook.
5. **`movie_titles = movies.set_index("movieId")["title"]`** — a `Series` letting you look up a movie's title by its `movieId`.
6. **`idx_to_title = {i: movie_titles.get(mid, "Unknown") for i, mid in enumerate(movie_ids)}`** — walks through `movie_ids` (which is index-ordered, i.e. `movie_ids[i]` is the `movieId` for `movie_idx == i`), and for each builds a dict entry `movie_idx -> title`. `.get(mid, "Unknown")` guards against a `movieId` present in `ratings.csv` but missing from `movies.csv` (shouldn't happen per the README, but cheap to guard against).
7. **`title_to_idx = {t: i for i, t in idx_to_title.items()}`** — the inverse dict, `title -> movie_idx`, used by `similar_movies()` (cell 7) and `similar_by_genre()` (cell 8) to turn a title you type in into a matrix index.

---

## Cell 5 — Train/test split

```python
train_df, test_df = train_test_split(
    ratings_f, test_size=0.2, random_state=RANDOM_STATE
)
```

1. **`train_test_split(ratings_f, test_size=0.2, random_state=RANDOM_STATE)`** — shuffles and splits the *rows* of `ratings_f` (individual `(user, movie, rating)` triples) 80/20. This is a **per-rating** split, not a per-user or per-movie split — every user and movie can appear in both `train_df` and `test_df`, just with different specific ratings in each. That's what makes it a fair test for "can the model predict a rating it hasn't seen for a user/movie pair it *has* seen other examples of," which is exactly the collaborative-filtering task.
2. `random_state=RANDOM_STATE` makes the split reproducible.

---

## Cell 6a — Build the mean-centered training matrix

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
```

This cell exists to solve one specific problem: a sparse matrix's "empty" cells are `0`, but `0` is not a valid rating — if you just dump raw ratings into a sparse matrix and factorize it, `TruncatedSVD` can't distinguish "this user rated this movie 0 stars" from "this user never rated this movie," and ends up biasing every prediction toward 0. The fix is to store *how far each rating is from that movie's average*, so an empty (implicit-zero) cell reads as "no information / assume average," not "hated it."

1. **`global_mean = train_df["rating"].mean()`** — the single average rating across the whole training set (a fallback for movies with no training-set ratings — this can happen for tiny numbers of movies where every rating of theirs landed in the test split).
2. **`movie_mean = train_df.groupby("movie_idx")["rating"].mean()`** — a `Series` indexed by `movie_idx`, giving each movie's average rating *within the training set only* (using `test_df` here would leak test information into the model).
3. **`movie_mean_arr = np.full(n_movies, global_mean, dtype="float32")`** — a plain NumPy array of length `n_movies`, pre-filled with `global_mean` everywhere.
4. **`movie_mean_arr[movie_mean.index.to_numpy()] = movie_mean.to_numpy()`** — overwrites the entries for movies that *do* have training ratings with their actual per-movie mean, leaving the global-mean fallback in place only for the movies that don't. This gives a dense, fast-to-index array version of "each movie's baseline rating," used repeatedly later (cells 6c, 9, 11.1, 11.2).
5. **`train_df["movie_idx"].map(movie_mean)`** — looks up each training row's movie's mean rating (a Series aligned to `train_df`'s rows).
6. **`residual = (train_df["rating"] - ...).astype("float32")`** — for every training rating, computes `rating - movie_mean`: positive if the user rated it above that movie's average, negative if below, ~0 if about average. This residual is what actually goes into the matrix.
7. **`sp.csr_matrix((residual, (train_df["user_idx"], train_df["movie_idx"])), shape=(n_users, n_movies))`** — this is the standard `scipy.sparse` "COO-style" constructor: it's given `(data, (row_indices, col_indices))` and builds a `[n_users x n_movies]` compressed-sparse-row matrix where, for each training row `i`, `train_matrix[user_idx[i], movie_idx[i]] = residual[i]`. Every cell not mentioned defaults to `0` — which, thanks to the residual trick above, now correctly means "assume this movie's average," not "0 stars."

---

## Cell 6b — Fit `TruncatedSVD`

```python
N_COMPONENTS = 50
svd = TruncatedSVD(n_components=N_COMPONENTS, random_state=RANDOM_STATE)
user_factors = svd.fit_transform(train_matrix)
movie_factors = svd.components_
```

1. **`N_COMPONENTS = 50`** — the number of latent factors (`k`) to compress each user/movie down to. This is the model's main hyperparameter — see the tuning note at the end of §6 in `GUIDE.md`.
2. **`TruncatedSVD(n_components=50, random_state=RANDOM_STATE)`** — configures (but doesn't yet fit) a truncated singular value decomposition, sklearn's sparse-matrix-friendly dimensionality-reduction tool (unlike full SVD, it never densifies the matrix, which is what makes it usable here).
3. **`svd.fit_transform(train_matrix)`** — factorizes the `[n_users x n_movies]` sparse residual matrix into a low-rank approximation, and directly returns the "compressed" representation of every user as a `[n_users x k]` array — `user_factors[u]` is user `u`'s 50-number latent profile.
4. **`svd.components_`** — after fitting, this attribute holds the `[k x n_movies]` matrix of movie latent profiles — `movie_factors[:, m]` is movie `m`'s 50-number latent profile. Together, `user_factors @ movie_factors` reconstructs (an approximation of) the full residual matrix.
5. `svd.explained_variance_ratio_.sum()` (printed, not stored) tells you what fraction of the residual matrix's variance those 50 components capture — a quick check on whether `N_COMPONENTS` is in a reasonable range.

---

## Cell 6c — Predict & evaluate

```python
def predict_ratings(user_idx, movie_idx):
    scores = np.einsum("ij,ij->i", user_factors[user_idx], movie_factors[:, movie_idx].T)
    scores = scores + movie_mean_arr[movie_idx]
    return np.clip(scores, 0.5, 5.0)

test_pred = predict_ratings(test_df["user_idx"].to_numpy(), test_df["movie_idx"].to_numpy())
test_true = test_df["rating"].to_numpy()

rmse = np.sqrt(mean_squared_error(test_true, test_pred))
mae = mean_absolute_error(test_true, test_pred)
baseline_rmse = np.sqrt(mean_squared_error(test_true, movie_mean_arr[test_df["movie_idx"]]))
```

1. **`predict_ratings(user_idx, movie_idx)`** takes two *parallel arrays* (not single values) so it can score an entire test set in one vectorized call instead of looping row by row.
2. **`user_factors[user_idx]`** — fancy-indexing: given an array of user indices, returns a `[len(user_idx), k]` array, one latent-factor row per requested user (with repeats if a user appears multiple times).
3. **`movie_factors[:, movie_idx].T`** — similarly selects one latent-factor column per requested movie, then transposes so it's also `[len(movie_idx), k]` — same shape as the user side, row-aligned.
4. **`np.einsum("ij,ij->i", A, B)`** — computes, for each row `i`, the dot product of `A[i]` and `B[i]`, i.e. the batched per-pair dot product `user_factors[u] · movie_factors[:, m]` for every `(u, m)` pair in the input arrays simultaneously. This reconstructs the *residual* prediction (how far above/below the movie's average this user is predicted to rate it).
5. **`scores + movie_mean_arr[movie_idx]`** — adds each pair's movie-average baseline back on, undoing the mean-centering from cell 6a and turning the residual prediction back into a predicted star rating.
6. **`np.clip(scores, 0.5, 5.0)`** — the raw reconstruction can technically fall outside the valid 0.5–5.0 star range (nothing in the math constrains it); clipping keeps predictions valid.
7. **`predict_ratings(test_df["user_idx"].to_numpy(), test_df["movie_idx"].to_numpy())`** — scores every row in the held-out test set at once.
8. **`rmse` / `mae`** — standard regression error metrics comparing `test_pred` to the real `test_true` ratings; lower is better.
9. **`baseline_rmse`** — the error you'd get by *always* predicting "this movie's average rating," with no personalization at all (`movie_mean_arr[test_df["movie_idx"]]`, no `user_factors` involved). This is the bar the SVD model has to clear to prove the extra machinery is worth it — if `rmse` isn't meaningfully below `baseline_rmse`, the latent factors aren't adding value.

---

## Cell 7 — Item-based k-NN

```python
raw_matrix = sp.csr_matrix(
    (train_df["rating"], (train_df["user_idx"], train_df["movie_idx"])),
    shape=(n_users, n_movies),
)
item_matrix = raw_matrix.T.tocsr()

item_knn = NearestNeighbors(metric="cosine", algorithm="brute")
item_knn.fit(item_matrix)

def similar_movies(title, n=10):
    idx = title_to_idx[title]
    distances, indices = item_knn.kneighbors(item_matrix[idx], n_neighbors=n + 1)
    return [(idx_to_title[i], 1 - d) for d, i in zip(distances[0], indices[0]) if i != idx]
```

1. **`raw_matrix = sp.csr_matrix((train_df["rating"], (user_idx, movie_idx)), shape=(n_users, n_movies))`** — same construction pattern as cell 6a, but with **raw star ratings**, not mean-centered residuals. Item-item cosine similarity is comparing *rating patterns* across users, not correcting for popularity bias the way the SVD baseline does, so raw values are the conventional choice here.
2. **`item_matrix = raw_matrix.T.tocsr()`** — transposes to `[n_movies x n_users]` — for this model, each *row* needs to be one movie's vector of ratings across all users, since we're finding movies near other movies. `.tocsr()` re-converts to compressed-sparse-row format after the transpose (transposing a CSR matrix produces a CSC matrix internally; converting back keeps row-slicing, used below, efficient).
3. **`NearestNeighbors(metric="cosine", algorithm="brute")`** — configures a k-NN index using cosine distance (`1 - cosine similarity`) as the distance metric. `algorithm="brute"` is required for a sparse matrix with cosine metric — sklearn's tree-based algorithms (`kd_tree`/`ball_tree`) don't support sparse input.
4. **`item_knn.fit(item_matrix)`** — indexes all `n_movies` rows so nearest-neighbor queries can be run against them.
5. **`similar_movies(title, n=10)`**:
   - **`idx = title_to_idx[title]`** — looks up the movie's row index via the dict built in cell 4.
   - **`item_knn.kneighbors(item_matrix[idx], n_neighbors=n + 1)`** — finds the `n+1` closest rows (movies) to `item_matrix[idx]` by cosine distance. It's `n + 1`, not `n`, because a movie is always its own closest neighbor (distance 0) — that self-match gets filtered out below, so asking for one extra guarantees `n` *other* results remain. Returns two arrays: `distances` (cosine distances, smaller = more similar) and `indices` (the corresponding movie indices).
   - **`1 - d`** — converts cosine *distance* back to cosine *similarity* (they're complements) for a more intuitive "higher = more similar" output.
   - **`if i != idx`** — drops the self-match described above.

---

## Cell 8 — Content-based (genre) similarity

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
```

1. **`movies[movies["movieId"].isin(movie_ids)]`** — restricts the full `movies` table down to just the movies that survived filtering in cell 3 (so this model's movie set lines up with the CF models').
2. **`.str.replace("|", " ", regex=False)`** — `genres` is stored pipe-separated, e.g. `"Adventure|Animation|Children|Comedy|Fantasy"`. `TfidfVectorizer` tokenizes on whitespace by default, so swapping `|` for a space turns that into separate tokens (`"Adventure Animation Children Comedy Fantasy"`) it can vectorize as if each genre were a word. `regex=False` treats `"|"` as a literal character rather than a regex alternation operator (which it would otherwise be interpreted as).
3. **`TfidfVectorizer().fit_transform(...)`** — builds a vocabulary of every distinct genre token, then represents each movie as a TF-IDF weighted vector over that vocabulary (rarer genres, like `Film-Noir`, get more weight than common ones, like `Drama`, when they appear — that's what makes two Film-Noir movies score as more distinctively similar than two Drama movies).
4. **`movies_f.reset_index(drop=True)`** — after the `.isin(...)` filter, `movies_f`'s index has gaps (it kept the original row numbers from `movies`); resetting to a clean `0..len-1` index makes those positions line up exactly with `genre_matrix`'s rows (row `i` of `genre_matrix` corresponds to `movies_f.iloc[i]`).
5. **`title_to_row = pd.Series(movies_f.index, index=movies_f["title"])`** — a `title -> row number` lookup, analogous to `title_to_idx` from cell 4 but scoped to this model's own row ordering.
6. **`similar_by_genre(title, n=10)`**:
   - **`row = title_to_row[title]`** — the query movie's row in `genre_matrix`.
   - **`cosine_similarity(genre_matrix[row], genre_matrix).ravel()`** — computes cosine similarity between the one query row and *every* row in `genre_matrix`, returning a `[1, n_movies]` array; `.ravel()` flattens it to 1-D.
   - **`sims.argsort()[::-1]`** — `argsort()` returns indices that would sort `sims` ascending; `[::-1]` reverses that to descending, so the most-similar movies come first.
   - **`if i != row`** — drops the query movie matching itself (guaranteed similarity 1.0).
   - **`[:n]`** — keeps the top `n`.
   - **`zip(movies_f["title"].iloc[top], sims[top])`** — pairs each selected row's title with its similarity score.

---

## Cell 9 — Combine into `recommend_for_user`

```python
def recommend_for_user(user_id, n=10):
    if user_id not in user_ids:
        raise ValueError(...)
    u_idx = np.searchsorted(user_ids, user_id)
    scores = user_factors[u_idx] @ movie_factors + movie_mean_arr
    seen = set(ratings_f.loc[ratings_f["user_idx"] == u_idx, "movie_idx"])
    order = np.argsort(scores)[::-1]
    return [(idx_to_title[i], float(scores[i])) for i in order if i not in seen][:n]
```

1. **`if user_id not in user_ids: raise ValueError(...)`** — guards against being asked for a `userId` that either doesn't exist or got dropped by the filtering in cell 3 (this function only knows about users present in `ratings_f`).
2. **`u_idx = np.searchsorted(user_ids, user_id)`** — `user_ids` (from cell 4) is sorted (that's how `pd.Categorical` builds `.categories`), so binary search (`searchsorted`) finds `user_id`'s position in it in O(log n) — this converts the real `userId` into the compact `user_idx` used by `user_factors`.
3. **`user_factors[u_idx] @ movie_factors`** — this user's latent-factor row (`[k]`) matrix-multiplied against the *entire* `[k x n_movies]` movie-factors matrix, in one shot producing a `[n_movies]` array: the predicted residual score for this user against every movie in the catalog simultaneously (this is the same math as `predict_ratings` in cell 6c, just batched over all movies for one user instead of over specific pairs).
4. **`+ movie_mean_arr`** — adds each movie's baseline average back on (elementwise, since both are length `n_movies`), same de-centering step as cell 6c.
5. **`seen = set(ratings_f.loc[ratings_f["user_idx"] == u_idx, "movie_idx"])`** — filters `ratings_f` down to this user's rows and collects the set of `movie_idx` values they've already rated (across train *and* test — this function is meant for "what would I recommend right now," so it should never resurface something the user's already rated).
6. **`order = np.argsort(scores)[::-1]`** — indices that sort `scores` descending, i.e. the movie indices ranked best-predicted to worst.
7. **`[(idx_to_title[i], float(scores[i])) for i in order if i not in seen][:n]`** — walks `order` best-first, skips anything in `seen`, converts each surviving `movie_idx` to a title via `idx_to_title`, and keeps the first `n`.

---

## Cell 10 — Persist artifacts

```python
os.makedirs("artifacts", exist_ok=True)
joblib.dump(svd, "artifacts/svd_model.joblib")
joblib.dump(item_knn, "artifacts/item_knn.joblib")
joblib.dump(tfidf, "artifacts/tfidf_genres.joblib")
joblib.dump({...}, "artifacts/lookup_tables.joblib")
```

1. **`os.makedirs("artifacts", exist_ok=True)`** — creates the output folder if it doesn't exist yet; `exist_ok=True` means re-running this cell doesn't error out if it's already there.
2. **`joblib.dump(svd, ...)`** / **`joblib.dump(item_knn, ...)`** / **`joblib.dump(tfidf, ...)`** — `joblib` is sklearn's recommended serializer (more efficient than plain `pickle` for objects holding large NumPy arrays, which all three of these fitted models do internally). Saves each fitted model object to its own file.
3. **The fourth `joblib.dump({...}, "artifacts/lookup_tables.joblib")`** — bundles everything that *isn't* a fitted sklearn model but is still required to reproduce `recommend_for_user`/`similar_movies` at serving time — the factor matrices, the bias array, and all four id/title lookup structures — into one dict and saves it as a single file, so a separate serving script can `joblib.load` its way back to a working recommender without re-reading `ratings.csv` or re-running training.

---

## Cell 11.1 — Precision@K / Recall@K / Hit Rate@K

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
```

1. **`K`, `LIKE_THRESHOLD`** — the two knobs of this evaluation: how many recommendations count as "the list" (`K`), and what rating counts as "the user actually liked this" (`4.0`+).
2. **`seen_by_user = train_df.groupby("user_idx")["movie_idx"].apply(set)`** — for each user, the set of movies they rated *in the training set*. Deliberately `train_df`, not `ratings_f` like `recommend_for_user` uses in cell 9 — this simulates "what the model knew at training time," and test-set movies must stay eligible to be recommended so they can be checked against.
3. **`test_liked = test_df[test_df["rating"] >= LIKE_THRESHOLD]`** — the subset of held-out ratings that count as "liked."
4. **`relevant_by_user = test_liked.groupby("user_idx")["movie_idx"].apply(set)`** — for each user, the set of movies they liked *in the test set* — the "ground truth" this cell checks recommendations against.
5. **`rng = np.random.default_rng(RANDOM_STATE)`** — a local, explicitly-seeded random generator (independent of the global `np.random.seed` call in cell 0), used so this cell's sampling is reproducible on its own.
6. **`eval_users = relevant_by_user.index.to_numpy()`** — only users who have *at least one* liked test movie are worth evaluating (recall is undefined — divide by zero — for a user with none).
7. **`sample_users = rng.choice(eval_users, size=min(2000, len(eval_users)), replace=False)`** — randomly samples up to 2,000 eligible users without repeats, to keep the loop below fast; `min(...)` guards the (unlikely, post-filtering) case where fewer than 2,000 eligible users exist.
8. **The loop, per sampled user `u`**:
   - **`scores = user_factors[u] @ movie_factors + movie_mean_arr`** — same per-user scoring as `recommend_for_user` (cell 9).
   - **`seen = seen_by_user.get(u, set())`** — this user's train-time-known movies (`.get(..., set())` handles a user with no training ratings at all, though filtering makes that rare).
   - **`top_k = [i for i in order if i not in seen][:K]`** — the model's actual top-`K` recommendation list for this user, excluding what it already knew about.
   - **`relevant = relevant_by_user[u]`** — this user's ground-truth liked test movies.
   - **`hit_set = set(top_k) & relevant`** — the overlap: recommended movies that turned out to be ones the user actually liked.
   - **`precisions.append(len(hit_set) / K)`** — *of the K things recommended, what fraction were correct?*
   - **`recalls.append(len(hit_set) / len(relevant))`** — *of all the things this user actually liked, what fraction did the top-K catch?*
   - **`hits.append(1 if hit_set else 0)`** — *did the list contain at least one correct recommendation at all?* — averaged later into "Hit Rate," a coarser but easier-to-interpret signal than precision/recall.
9. The final `print`s just average each list with `np.mean(...)`.

---

## Cell 11.1b — Popularity baseline comparison

```python
movie_popularity = train_df["movie_idx"].value_counts()
top_popular = movie_popularity.index.to_numpy()

pop_precisions, pop_recalls, pop_hits = [], [], []
for u in sample_users:
    seen = seen_by_user.get(u, set())
    top_k = [m for m in top_popular if m not in seen][:K]
    relevant = relevant_by_user[u]
    hit_set = set(top_k) & relevant
    pop_precisions.append(len(hit_set) / K)
    pop_recalls.append(len(hit_set) / len(relevant))
    pop_hits.append(1 if hit_set else 0)
...
```

1. **`movie_popularity = train_df["movie_idx"].value_counts()`** — counts how many training ratings each movie has; `.value_counts()` sorts descending by default, so index position 0 is the single most-rated movie in the training set.
2. **`top_popular = movie_popularity.index.to_numpy()`** — just the `movie_idx` values in that popularity order, discarding the counts themselves — this array *is* the baseline recommender: "recommend index 0 first, then index 1, …" to literally everyone, with zero personalization.
3. **The loop mirrors cell 11.1's structure exactly**, with one substitution: instead of `order = np.argsort(scores)[::-1]` (personalized, different per user), every user reads from the same fixed `top_popular` array.
4. **`seen = seen_by_user.get(u, set())`** — still per-user, since even a non-personalized baseline shouldn't recommend a movie the user has already rated; this is the one place the baseline is allowed to differ per user, and it's a fairness requirement for the comparison, not personalization.
5. **`top_k = [m for m in top_popular if m not in seen][:K]`** — walks the fixed popularity ranking, skips this user's already-seen movies, keeps the first `K`. Note this does *not* need `np.argsort` (the array is already sorted by popularity), unlike the SVD version.
6. **`relevant`, `hit_set`, and the three `.append(...)` calls** — identical math to cell 11.1, just accumulating into `pop_precisions`/`pop_recalls`/`pop_hits` instead of `precisions`/`recalls`/`hits`.
7. **The comparison table loop** — zips the SVD lists (`precisions`, `recalls`, `hits` — the exact same objects populated in cell 11.1, still in memory) against the new popularity lists metric-by-metric, computes `np.mean(...)` of each, and expresses the SVD value as a `%` lift over the popularity value: `(svd_mean - pop_mean) / pop_mean * 100`. This is the number that actually answers "is the model worth it" — the raw Precision/Recall/Hit-Rate values from cell 11.1 can't answer that alone, only a same-users, same-K comparison against a non-personalized baseline can.

---

## Cell 11.1c — Sweeping `N_COMPONENTS`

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
    ...
```

1. **`CANDIDATE_COMPONENTS = [10, 20, 50, 100, 200]`** — the same values suggested in cell 6b's tuning note, now actually swept instead of manually re-run one at a time.
2. **`pop_precision_mean = np.mean(pop_precisions)`, `pop_hit_mean = np.mean(pop_hits)`** — pulled out once, before the loop, from cell 11.1b's already-computed lists. The popularity baseline doesn't depend on `N_COMPONENTS` at all (it never touches `user_factors`/`movie_factors`), so it's wasteful — and would be silently wrong if `sample_users` changed between calls — to recompute it inside the loop; instead every candidate `k` is compared against this one fixed reference.
3. **`for k in CANDIDATE_COMPONENTS:`** — the loop body refits everything from scratch for each candidate.
4. **`svd_k = TruncatedSVD(n_components=k, ...)`, `uf_k = svd_k.fit_transform(train_matrix)`, `mf_k = svd_k.components_`** — identical to cell 6b, but named with a `_k` suffix so this loop doesn't clobber the `svd`/`user_factors`/`movie_factors` objects your earlier cells (and `recommend_for_user`) still depend on. `train_matrix` itself (the mean-centered residual matrix from cell 6a) is untouched — only the factorization changes per candidate, not the input.
5. **`explained = svd_k.explained_variance_ratio_.sum()`** — same diagnostic as cell 6b, recorded per candidate this time instead of just printed once.
6. **The inner `for u in sample_users:` loop** — line-for-line the same scoring/precision/recall/hit-rate logic as cell 11.1, just using this candidate's `uf_k`/`mf_k` instead of the global `user_factors`/`movie_factors`, and accumulating into `_k`-suffixed lists so nothing leaks into the next iteration of the outer loop.
7. **`sweep_rows.append({...})`** — one dict per candidate `k`, holding its explained variance, its own Precision/Recall/Hit-Rate@10, and — the two numbers that actually matter — `precision_lift_%` and `hit_rate_lift_%`, each computed the same way as cell 11.1b's `lift` column but against the fixed `pop_precision_mean`/`pop_hit_mean` from step 2.
8. **`sweep_df = pd.DataFrame(sweep_rows)`** — turns the list of dicts into a table, one row per candidate, for easy reading and for the plot below.

### The sweep plot

1. **Two panels, one axis each** (never combining explained-variance and %-lift on one dual-axis chart — different units, different scales).
2. **Shared setup loop (`for ax in (ax_var, ax_lift):`)** — same recessive-chrome pattern as cell 3.1 (hairline gridlines, muted ticks, hidden top/right spines), plus one addition: `ax.axvline(50, ...)` on both panels, marking where your existing `N_COMPONENTS=50` result sits, so the sweep is anchored to the number you already have rather than floating in isolation.
3. **Left panel** — `explained_variance` vs `n_components`, single blue line: does adding components actually explain more of the matrix's variance? (Mechanically it must be non-decreasing — the question is how steeply.)
4. **Right panel** — two lines, `precision_lift_%` and `hit_rate_lift_%` vs `n_components`, in the palette's fixed categorical order (blue first, orange second) with a legend since there are two series. `ax_lift.axhline(0, ...)` draws the actual decision boundary — the `y=0` line *is* "breaks even with the popularity baseline"; any point above it beats popularity, any point below loses to it, which is what your `-31.4% / -19.1%` result from 11.1b looks like plotted at `n_components=50`.
5. **The annotation call** just labels that zero-line in-place instead of relying on a legend entry for it.

Reading the two panels together is the actual diagnostic: variance climbing while both lift lines stay at or below zero across the whole sweep means the zero-filled-matrix mechanism from 11.1b — not too few components — is the bottleneck.

---

## Cell 11.2 — Catalog coverage

```python
all_recommended = set()
for u in sample_users:
    scores = user_factors[u] @ movie_factors + movie_mean_arr
    seen = seen_by_user.get(u, set())
    order = np.argsort(scores)[::-1]
    all_recommended.update([i for i in order if i not in seen][:K])

coverage = len(all_recommended) / n_movies
```

1. **`all_recommended = set()`** — will accumulate every distinct movie that gets recommended to *anyone* in the sample.
2. The loop body recomputes each sampled user's top-`K` list exactly as in cell 11.1 (kept separate/self-contained rather than reusing state, so this cell can be re-run independently).
3. **`all_recommended.update([...])`** — adds this user's top-`K` movie indices into the running set (duplicates across users collapse automatically, since it's a `set`).
4. **`coverage = len(all_recommended) / n_movies`** — what fraction of the *entire catalog* ever showed up as a top-K recommendation to at least one of the sampled users. A low number means the model is funneling most users toward the same small pool of movies (a common failure mode with too few `N_COMPONENTS`, or with a `movie_mean_arr` bias term that's overpowering the personalized part of the score).

---

## Cell 11.3 — Qualitative spot checks

```python
for title in ["Toy Story (1995)", "Star Wars: Episode IV - A New Hope (1977)"]:
    print(title)
    for t, s in similar_movies(title, n=5):
        print(f"   {s:.3f}  {t}")
```

1. Simply calls the `similar_movies()` function from cell 7 on two well-known movies and prints the results.
2. This isn't measuring anything numerically — it's a human sanity check: if "Toy Story"'s nearest neighbors don't include other Pixar/animated/family films, or "Star Wars"'s don't include its own sequels, something upstream (filtering thresholds, matrix construction, the similarity metric) is likely off, even if the RMSE/precision numbers looked fine.

---

## Cell 11.4 — Smoke tests

```python
recs = recommend_for_user(int(user_ids[0]), n=10)
rec_titles = [t for t, _ in recs]
assert len(recs) == 10
assert len(set(rec_titles)) == len(rec_titles)
...
```

1. **`recs = recommend_for_user(int(user_ids[0]), n=10)`** — runs the end-to-end recommender for an arbitrary real user (the first one in `user_ids`).
2. **`assert len(recs) == 10`** — checks the function actually returns the requested count (would fail if, say, `seen` accidentally excluded almost the whole catalog).
3. **`assert len(set(rec_titles)) == len(rec_titles)`** — checks there are no duplicate titles in the list (would only trip if two different `movie_idx` values somehow mapped to the same title — a data-quality check more than a logic check).
4. **`already_seen_titles = {...}`** / **`assert not (set(rec_titles) & already_seen_titles)`** — independently recomputes what this user has already rated (using `ratings_f` directly rather than trusting `recommend_for_user`'s internal `seen` variable) and asserts *zero overlap* with the recommendations — this is the most important invariant: never re-recommend something the user's already rated.
5. **`sims = similar_movies(...)`** / **`assert all(t != "Toy Story (1995)" ...)`** — checks the self-match-exclusion logic from cell 7 actually works.
6. **`assert all(-1.0 <= s <= 1.0 for _, s in sims)`** — cosine similarity is mathematically bounded to `[-1, 1]`; this would only fail if the distance/similarity conversion (`1 - d`) were somehow wrong.
7. **`sample_pred = predict_ratings(...)`** / **`assert sample_pred.min() >= 0.5 and sample_pred.max() <= 5.0`** — checks the `np.clip(...)` in cell 6c is actually doing its job on real data, not just in theory.
8. None of these assertions *prove* the model is good — they prove the code isn't obviously broken. That's the right bar for a smoke test: fast, cheap, catches regressions when you go back and change `MIN_MOVIE_RATINGS` or `N_COMPONENTS` later.

---

## Quick reference: what feeds into what

```
ratings.csv, movies.csv
        │
        ▼
   ratings, movies  (cell 1)
        │
        ▼
   ratings_f  (cell 3 — filtered)
        │
        ▼
   user_idx/movie_idx, user_ids/movie_ids,
   idx_to_title/title_to_idx  (cell 4)
        │
        ▼
   train_df, test_df  (cell 5)
        │
   ┌────┼─────────────────┬───────────────┐
   ▼    ▼                 ▼               ▼
train_matrix          raw_matrix      movies_f/genre_matrix
(6a, residuals)     (7, raw ratings)     (8, TF-IDF)
   │                     │                  │
   ▼                     ▼                  ▼
svd → user_factors,   item_knn          tfidf
      movie_factors        │                │
   │                       ▼                ▼
   │                 similar_movies()  similar_by_genre()
   ▼
predict_ratings(), recommend_for_user()  ← also used by §11.1/11.2 evaluation
   │
   ▼
artifacts/*.joblib  (cell 10)
```

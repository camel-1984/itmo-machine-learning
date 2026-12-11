import numpy as np
from gensim.models import Word2Vec
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer


def fit_tfidf(menus, dishes):
    vectorizer = TfidfVectorizer()
    menu_matrix = vectorizer.fit_transform(menus)
    dish_matrix = vectorizer.transform(dishes)
    return vectorizer, menu_matrix, dish_matrix


def fit_word2vec(sentences):
    return Word2Vec(sentences=sentences, sg=1, negative=3, min_count=2, workers=1, seed=42)


def mean_vector(tokens, wv):
    vectors = [wv[token] for token in tokens if token in wv]
    if not vectors:
        return np.zeros(wv.vector_size, dtype=np.float32)
    return np.mean(vectors, axis=0)


def cosine_scores(rows, query):
    if sparse.issparse(query):
        query = query.toarray()
    query = np.asarray(query).ravel()
    if sparse.issparse(rows):
        rows = rows.tocsr().astype(np.float64, copy=False)
        row_norms = np.sqrt(np.asarray(rows.multiply(rows).sum(axis=1)).ravel())
    else:
        rows = np.asarray(rows)
        if rows.dtype == query.dtype == np.float32:
            query_norm = np.sqrt(np.einsum("i,i->", query, query))
            if query_norm == 0:
                return np.zeros(rows.shape[0], dtype=np.float32)
            row_norms = np.sqrt(np.einsum("ij,ij->i", rows, rows))
            unit_rows = np.divide(
                rows, row_norms[:, None], out=np.zeros_like(rows), where=row_norms[:, None] > 0
            )
            return unit_rows @ (query / query_norm)
        rows = rows.astype(np.float64, copy=False)
        row_norms = np.linalg.norm(rows, axis=1)
    query = query.astype(np.float64, copy=False)
    products = rows @ query
    norms = row_norms * np.linalg.norm(query)
    return np.divide(products, norms, out=np.zeros_like(products), where=norms > 0)


def rank_restaurants(rows, city, k=3):
    city_rows = rows.loc[rows["city"].eq(city)]
    if city_rows.empty or k <= 0:
        return []

    order_size = int(city_rows["item_index"].max()) + 1
    best = city_rows.loc[city_rows["matched"]].sort_values(
        "dish_score", ascending=False, kind="stable"
    ).drop_duplicates(["restaurant_id", "item_index"])

    ranked = []
    for restaurant_id, matches in best.groupby("restaurant_id"):
        dish_ids = [None] * order_size
        for item_index, dish_id in zip(matches["item_index"], matches["dish_id"]):
            dish_ids[item_index] = dish_id
        coverage = tuple(dish_id is not None for dish_id in dish_ids)
        similarity = ((matches["dish_score"] + matches["menu_score"]) / 2).mean()
        ranked.append(((len(matches), coverage, similarity), restaurant_id, dish_ids))

    ranked.sort(key=lambda entry: entry[0], reverse=True)
    return [(restaurant_id, dish_ids) for _, restaurant_id, dish_ids in ranked[:k]]

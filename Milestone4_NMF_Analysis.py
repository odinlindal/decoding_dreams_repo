"""Run: python Milestone4_NMF_Analysis.py PreprocessedIzzysDreams.xlsx nmf_results.json."""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits


def main(input_path, output_path):
    dreams = pd.read_excel(input_path, usecols=["report", "NoStopWords", "age_bracket"])
    dreams = dreams.loc[dreams["age_bracket"].notna()].copy()
    dreams["age_bracket"] = dreams["age_bracket"].str.replace("–", "-")
    dreams["clean"] = dreams["NoStopWords"].fillna("").str.lower()
    dreams = dreams.loc[dreams["clean"].str.split().str.len().ge(5)]
    vectorizer = TfidfVectorizer(tokenizer=str.split, token_pattern=None, min_df=5, max_df=0.5)
    matrix = vectorizer.fit_transform(dreams["clean"])
    has_terms = np.diff(matrix.indptr) > 0
    matrix = matrix[has_terms]
    dreams = dreams.loc[has_terms].reset_index(drop=True)
    terms = vectorizer.get_feature_names_out()
    presence = matrix.astype(bool).astype(np.int32).tocsc()
    counts = np.asarray(presence.sum(axis=0)).ravel()
    n = len(dreams)
    norm = np.sqrt(matrix.multiply(matrix).sum())

    def topic_coherence(term_ids):
        # Mean pairwise document-level NPMI of the ten highest-weight terms.
        subset = presence[:, term_ids]
        cooccurrences = (subset.T @ subset).toarray() / n
        values = []
        for a, b in itertools.combinations(range(len(term_ids)), 2):
            joint = cooccurrences[a, b]
            if joint == 0:
                values.append(-1.0)
            else:
                marginal_product = counts[term_ids[a]] * counts[term_ids[b]] / n**2
                values.append(np.log(joint / marginal_product) / -np.log(joint))
        return float(np.mean(values))

    results = []
    for k in range(2, 21):
        model = NMF(n_components=k, init="nndsvdar", solver="cd",
                    max_iter=1200, tol=1e-4, random_state=42)
        weights = model.fit_transform(matrix)
        # Normalize topic-term rows to unit L1 so document weights are on a common scale.
        weights *= model.components_.sum(axis=1)
        assignments = weights.argmax(axis=1)
        bracket_shares = (
            pd.crosstab(dreams["age_bracket"], assignments, normalize="index")
            .reindex(columns=range(k), fill_value=0) * 100
        )
        topics = []
        for tid, component in enumerate(model.components_):
            top_ids = component.argsort()[-10:][::-1]
            examples = weights[:, tid].argsort()[-3:][::-1]
            topics.append({
                "id": tid,
                "words": terms[top_ids].tolist(),
                "npmi": topic_coherence(top_ids),
                "examples": [
                    {"age_bracket": dreams.loc[row, "age_bracket"],
                     "report": str(dreams.loc[row, "report"])[:500]}
                    for row in examples
                ],
                "dominant_pct_by_age": bracket_shares[tid].round(2).to_dict(),
            })
        row = {"k": k, "relative_error": float(model.reconstruction_err_ / norm),
               "npmi": float(np.mean([topic["npmi"] for topic in topics])),
               "iterations": model.n_iter_, "topics": topics}
        results.append(row)
        print(k, round(row["relative_error"], 5), round(row["npmi"], 4),
              model.n_iter_, flush=True)

    ranks = np.array([row["k"] for row in results])
    errors = np.array([row["relative_error"] for row in results])
    x = (ranks - ranks[0]) / (ranks[-1] - ranks[0])
    y = (errors - errors[-1]) / (errors[0] - errors[-1])
    elbow_k = int(ranks[np.argmax(1 - x - y)])
    payload = {"dreams": n, "vocabulary": len(terms),
               "age_counts": dreams["age_bracket"].value_counts().sort_index().to_dict(),
               "elbow_k": elbow_k,
               "coherence_k": max(results, key=lambda row: row["npmi"])["k"],
               "results": results}
    Path(output_path).write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main(sys.argv[1], sys.argv[2])

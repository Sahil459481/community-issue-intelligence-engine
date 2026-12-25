"""Semantic issue grouping with honest baselines and FULL row-count preservation.

Key design fix over the original notebook pipeline:
- Unique templates are deduplicated ONLY for embedding computation speed.
- Clustering is evaluated on RAW cosine space (NOT UMAP-compressed 10D space!).
- Cluster assignments are compared against a TF-IDF + KMeans baseline AND
  against HDBSCAN (reporting noise rate honestly).
- Final cluster labels are MERGED BACK onto ALL rows of the cleaned dataset so
  frequency, geography, timestamps, and resolution metrics are 100% preserved.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import hdbscan
import numpy as np
import pandas as pd
import umap
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score

from src.config import load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def _weighted_purity(cluster_labels: np.ndarray, true_labels: np.ndarray, weights: np.ndarray) -> float:
    """Compute ticket-weighted cluster purity against a reference taxonomy (agency)."""
    total_w = float(weights.sum())
    if total_w <= 0:
        return 0.0
    correct = 0.0
    for cid in np.unique(cluster_labels):
        if cid == -1:
            continue
        mask = cluster_labels == cid
        w_sub = weights[mask]
        y_sub = true_labels[mask]
        # Sum weights per agency inside this cluster and take the dominant one.
        tmp = pd.DataFrame({"y": y_sub, "w": w_sub}).groupby("y", observed=True)["w"].sum()
        correct += float(tmp.max())
    return correct / total_w


def _evaluate_clustering(
    name: str,
    eval_embeddings: np.ndarray,
    labels: np.ndarray,
    agencies: np.ndarray,
    weights: np.ndarray,
) -> dict[str, Any]:
    """Evaluate a clustering strictly on raw embedding cosine space + reference agency alignment."""
    valid_mask = labels != -1
    n_noise = int((~valid_mask).sum())
    noise_pct = float(n_noise / len(labels) * 100.0)
    noise_ticket_pct = float(weights[~valid_mask].sum() / weights.sum() * 100.0)
    n_clusters = int(len(set(labels[valid_mask])))

    cluster_sizes = [float(weights[labels == cid].sum()) for cid in set(labels[valid_mask])]
    min_cluster_tickets = int(min(cluster_sizes)) if cluster_sizes else 0
    max_cluster_share_pct = round(float(max(cluster_sizes) / weights.sum() * 100.0), 2) if cluster_sizes else 0.0

    result: dict[str, Any] = {
        "model": name,
        "n_clusters": n_clusters,
        "min_cluster_tickets": min_cluster_tickets,
        "max_cluster_share_pct": max_cluster_share_pct,
        "template_noise_pct": round(noise_pct, 2),
        "ticket_noise_pct": round(noise_ticket_pct, 2),
        "silhouette_cosine_raw": None,
        "davies_bouldin_raw": None,
        "agency_purity_weighted": round(_weighted_purity(labels, agencies, weights), 4),
        "agency_ari_templates": round(float(adjusted_rand_score(agencies[valid_mask], labels[valid_mask])), 4)
        if valid_mask.sum() > 1 and n_clusters >= 2
        else 0.0,
    }

    if valid_mask.sum() > n_clusters >= 2:
        X_v = eval_embeddings[valid_mask]
        y_v = labels[valid_mask]
        result["silhouette_cosine_raw"] = round(float(silhouette_score(X_v, y_v, metric="cosine")), 4)
        result["davies_bouldin_raw"] = round(float(davies_bouldin_score(X_v, y_v)), 4)

    return result


def _generate_ctfidf_labels(
    templates: pd.DataFrame,
    cluster_col: str = "cluster_id",
    top_n: int = 4,
) -> dict[int, str]:
    """Generate interpretable macro-issue labels weighted by ticket frequency."""
    cluster_docs: dict[int, str] = {}
    for cid, grp in templates.groupby(cluster_col):
        if cid == -1:
            continue
        # Weight terms logarithmically by ticket count so labels reflect real volume, not rare typos.
        texts = []
        for _, row in grp.iterrows():
            reps = max(1, int(np.round(np.log1p(row["ticket_count"]))))
            texts.extend([row["issue_template"]] * reps)
        cluster_docs[int(cid)] = " ".join(texts)

    cids = sorted(cluster_docs.keys())
    if not cids:
        return {}

    vec = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        min_df=1,
        max_features=3000,
        token_pattern=r"(?u)\b[a-zA-Z]{2,}\b",
    )
    mat = vec.fit_transform([cluster_docs[c] for c in cids]).toarray()
    vocab = np.array(vec.get_feature_names_out())

    labels: dict[int, str] = {}
    for idx, cid in enumerate(cids):
        order = np.argsort(mat[idx])[::-1]
        chosen: list[str] = []
        chosen_words: set[str] = set()
        for j in order:
            term = vocab[j]
            words = set(term.split())
            # Avoid near-duplicate labels like 'noise' + 'noise residential'.
            if words.issubset(chosen_words):
                continue
            chosen.append(term.title())
            chosen_words.update(words)
            if len(chosen) >= top_n:
                break
        labels[cid] = " / ".join(chosen[:3]) if chosen else f"Issue Group {cid}"

    return labels


def _compute_or_load_embeddings(
    texts: list[str],
    model_name: str,
    batch_size: int,
    cache_dir: Path,
) -> np.ndarray:
    """Encode unique templates with L2 normalization and hash-based caching."""
    digest = hashlib.sha256((model_name + "\n" + "\n".join(texts)).encode("utf-8")).hexdigest()[:12]
    emb_file = cache_dir / f"template_embeddings_{digest}.npy"
    if emb_file.exists():
        logger.info("Loaded cached L2-normalized embeddings from %s", emb_file.name)
        return np.load(emb_file)

    logger.info("Encoding %d unique issue templates with %s ...", len(texts), model_name)
    try:
        model = SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        model = SentenceTransformer(model_name)

    emb = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float32)
    np.save(emb_file, emb)
    return emb


def run_taxonomy(config_path: str | Path | None = None) -> dict[str, Any]:
    """Cluster unique issue templates, benchmark against baselines, and merge back to ALL rows."""
    cfg = load_config(config_path)
    processed_dir: Path = cfg["paths"]["processed_dir"]
    artifacts_dir: Path = cfg["paths"]["artifacts_dir"]
    tcfg = cfg["taxonomy"]

    df = pd.read_parquet(processed_dir / "ciie_clean.parquet")
    n_input_rows = len(df)
    logger.info("Loaded %d cleaned tickets for semantic issue grouping.", n_input_rows)

    # Aggregate unique templates ONLY for embedding efficiency — keep ticket counts & dominant agency.
    templates = (
        df.groupby("issue_template", observed=True)
        .agg(
            ticket_count=("unique_key", "count"),
            dominant_agency=("agency", lambda s: s.mode().iloc[0] if len(s.mode()) else "Unknown"),
            dominant_complaint_type=("complaint_type", lambda s: s.mode().iloc[0] if len(s.mode()) else "Unknown"),
            median_resolution_hours=("resolution_hours", "median"),
            open_rate=("is_open", "mean"),
        )
        .reset_index()
        .sort_values("ticket_count", ascending=False)
        .reset_index(drop=True)
    )

    texts = templates["issue_template"].tolist()
    weights = templates["ticket_count"].to_numpy(dtype=np.float64)
    agencies = templates["dominant_agency"].astype(str).to_numpy()

    # 1. Embed unique templates (L2-normalized -> cosine distance = spherical Euclidean distance).
    embeddings = _compute_or_load_embeddings(
        texts=texts,
        model_name=tcfg["embedding_model"],
        batch_size=int(tcfg["batch_size"]),
        cache_dir=artifacts_dir,
    )
    assert len(embeddings) == len(templates), "Template embedding row mismatch!"

    # 2. Honest baseline: TF-IDF (1-2 grams) + KMeans.
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=4000, sublinear_tf=True)
    X_tfidf = tfidf.fit_transform(texts)
    km_tfidf = KMeans(n_clusters=14, n_init=20, random_state=int(tcfg["random_state"]))
    tfidf_labels = km_tfidf.fit_predict(X_tfidf)

    benchmarks: list[dict[str, Any]] = [
        _evaluate_clustering("TF-IDF + KMeans (k=14 baseline)", X_tfidf.toarray(), tfidf_labels, agencies, weights)
    ]

    # 3. Evaluate spherical KMeans & cosine Agglomerative on RAW 384D embeddings across k.
    candidate_labels: dict[str, np.ndarray] = {}
    for k in tcfg["candidate_k_values"]:
        km = KMeans(n_clusters=int(k), n_init=20, random_state=int(tcfg["random_state"]))
        lbl_km = km.fit_predict(embeddings)
        name_km = f"MiniLM + Spherical KMeans (k={k})"
        candidate_labels[name_km] = lbl_km
        benchmarks.append(_evaluate_clustering(name_km, embeddings, lbl_km, agencies, weights))

        agg = AgglomerativeClustering(n_clusters=int(k), metric="cosine", linkage="average")
        lbl_agg = agg.fit_predict(embeddings)
        name_agg = f"MiniLM + Agglomerative Cosine (k={k})"
        candidate_labels[name_agg] = lbl_agg
        benchmarks.append(_evaluate_clustering(name_agg, embeddings, lbl_agg, agencies, weights))

    # 4. Also benchmark HDBSCAN (evaluated HONESTLY on raw 384D space, NOT UMAP 10D!).
    reducer_10d = umap.UMAP(
        n_neighbors=15,
        n_components=10,
        min_dist=0.0,
        metric="cosine",
        random_state=int(tcfg["random_state"]),
    )
    emb_10d = reducer_10d.fit_transform(embeddings)
    hdb = hdbscan.HDBSCAN(
        min_cluster_size=int(tcfg["hdbscan_min_cluster_size"]),
        min_samples=int(tcfg["hdbscan_min_samples"]),
        metric="euclidean",
        cluster_selection_method="eom",
    )
    lbl_hdb = hdb.fit_predict(emb_10d)
    benchmarks.append(_evaluate_clustering("MiniLM + UMAP10 + HDBSCAN (evaluated on raw 384D)", embeddings, lbl_hdb, agencies, weights))

    # Select best full-coverage MiniLM model using raw cosine silhouette + weighted agency purity
    # while penalizing degenerate singleton tails (<50 tickets) or giant (>30%) catch-all blobs.
    def _rank_key(row: dict[str, Any]) -> float:
        sil = row["silhouette_cosine_raw"] if row["silhouette_cosine_raw"] is not None else -1.0
        pur = row["agency_purity_weighted"]
        ari = row["agency_ari_templates"]
        balance_penalty = 0.0
        if row["min_cluster_tickets"] < 50:
            balance_penalty += 0.15
        if row["max_cluster_share_pct"] > 30.0:
            balance_penalty += 0.10
        return 0.50 * sil + 0.35 * pur + 0.15 * ari - balance_penalty

    minilm_full_coverage = [r for r in benchmarks if r["model"] in candidate_labels]
    best = max(minilm_full_coverage, key=_rank_key)
    selected_name = best["model"]
    selected_labels = candidate_labels[selected_name]
    logger.info("Selected clustering model: %s | metrics=%s", selected_name, best)

    templates["cluster_id"] = selected_labels.astype(int)
    label_map = _generate_ctfidf_labels(templates, top_n=int(tcfg.get("top_terms_per_cluster", 4)))
    templates["cluster_label"] = templates["cluster_id"].map(label_map).fillna("Other / Unclustered")

    # 2D UMAP projection strictly for visualization (never used for metric calculation!).
    viz_reducer = umap.UMAP(
        n_neighbors=20,
        n_components=2,
        min_dist=0.15,
        metric="cosine",
        random_state=int(tcfg["random_state"]),
    )
    emb_2d = viz_reducer.fit_transform(embeddings)
    templates["umap_x"] = emb_2d[:, 0].astype(np.float32)
    templates["umap_y"] = emb_2d[:, 1].astype(np.float32)

    # CRITICAL FIX: Merge cluster assignments BACK onto ALL rows (zero row loss!).
    mapping = templates[["issue_template", "cluster_id", "cluster_label"]]
    enriched = df.merge(mapping, on="issue_template", how="left", validate="many_to_one")
    assert len(enriched) == n_input_rows, f"Row count mismatch after merge: {len(enriched)} != {n_input_rows}"
    assert int(enriched["cluster_id"].isna().sum()) == 0, "Unmapped tickets found after merge!"

    # Build ticket-weighted cluster summary table.
    cluster_summary = (
        enriched.groupby(["cluster_id", "cluster_label"], observed=True)
        .agg(
            ticket_count=("unique_key", "count"),
            unique_templates=("issue_template", "nunique"),
            top_complaint_type=("complaint_type", lambda s: s.mode().iloc[0] if len(s.mode()) else "Unknown"),
            top_agency=("agency", lambda s: s.mode().iloc[0] if len(s.mode()) else "Unknown"),
            median_resolution_hours=("resolution_hours", "median"),
            open_rate_pct=("is_open", lambda s: round(float(s.mean() * 100), 2)),
        )
        .reset_index()
        .sort_values("ticket_count", ascending=False)
        .reset_index(drop=True)
    )
    cluster_summary["share_pct"] = (cluster_summary["ticket_count"] / len(enriched) * 100.0).round(2)

    enriched_path = processed_dir / "ciie_enriched.parquet"
    enriched.to_parquet(enriched_path, index=False)
    templates.to_parquet(artifacts_dir / "template_map.parquet", index=False)
    cluster_summary.to_parquet(artifacts_dir / "cluster_summary.parquet", index=False)

    metrics_payload = {
        "input_tickets": int(n_input_rows),
        "output_tickets": int(len(enriched)),
        "rows_preserved_pct": round(float(len(enriched) / n_input_rows * 100), 2),
        "unique_templates_embedded": int(len(templates)),
        "embedding_model": tcfg["embedding_model"],
        "selected_model": selected_name,
        "selected_metrics": best,
        "benchmarks": benchmarks,
    }
    (artifacts_dir / "taxonomy_metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    logger.info("Merged clusters back onto ALL %d rows -> %s", len(enriched), enriched_path)
    return metrics_payload


if __name__ == "__main__":
    run_taxonomy()

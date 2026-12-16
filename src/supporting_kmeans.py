"""SUPPORTING analysis (LO3 evidence): K-means structure check on DEVELOPMENT rows only.

Not used for model selection or thresholding; the locked test set is never touched.
Diagnosis labels are used ONLY after fitting, as a post-hoc diagnostic cross-tab.
Methods restricted to Lectures 10-12: Euclidean K-means, feature scaling,
SSE, average Silhouette, cluster sizes, and sensitivity to initialisation,
scaling and data (sub-sampling).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

K_RANGE = range(2, 7)
N_INIT_RUNS = 20      # single-start runs per K, to expose initialisation sensitivity
N_SUBSAMPLES = 20     # 80% sub-samples for data sensitivity


def run(Xd, yd, feat, seed, out_dir, fig_dir, plt):
    scaler = StandardScaler().fit(Xd)  # fitted on development rows only
    Z = scaler.transform(Xd)
    pd.DataFrame({"feature": feat, "scaler_mean": scaler.mean_, "scaler_scale": scaler.scale_,
                  "n_rows_seen": int(scaler.n_samples_seen_)}).to_csv(out_dir / "kmeans_scaler_fit_record.csv", index=False)

    # ---- K selection: SSE + Silhouette, best of 10 starts; sizes per K
    rows = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(Z)
        sizes = np.bincount(km.labels_, minlength=k)
        rows.append({"K": k, "SSE": round(km.inertia_, 2),
                     "avg_silhouette": round(silhouette_score(Z, km.labels_), 4),
                     "cluster_sizes": "/".join(map(str, sorted(sizes, reverse=True))),
                     "smallest_cluster": int(sizes.min())})
    ksel = pd.DataFrame(rows)
    ksel.to_csv(out_dir / "kmeans_k_selection.csv", index=False)
    k_best = int(ksel.loc[ksel.avg_silhouette.idxmax(), "K"])

    # ---- initialisation sensitivity: 20 single-start runs per K
    init_rows = []
    for k in K_RANGE:
        sse = np.array([KMeans(n_clusters=k, n_init=1, init="random", random_state=seed + r).fit(Z).inertia_
                        for r in range(N_INIT_RUNS)])
        best = sse.min()
        init_rows.append({"K": k, "runs": N_INIT_RUNS, "min_SSE": round(best, 2), "max_SSE": round(sse.max(), 2),
                          "runs_within_0.1pct_of_best": int((sse <= best * 1.001).sum())})
    pd.DataFrame(init_rows).to_csv(out_dir / "kmeans_init_sensitivity.csv", index=False)

    # ---- scaling sensitivity at the chosen K: raw units vs z-scores
    km_raw = KMeans(n_clusters=k_best, n_init=10, random_state=seed).fit(Xd)
    km_z = KMeans(n_clusters=k_best, n_init=10, random_state=seed).fit(Z)
    top_raw = pd.Series(Xd.var(axis=0), index=feat).sort_values(ascending=False)
    scal = pd.DataFrame([
        {"representation": "raw units (no scaling)", "K": k_best,
         "avg_silhouette_in_own_space": round(silhouette_score(Xd, km_raw.labels_), 4),
         "cluster_sizes": "/".join(map(str, sorted(np.bincount(km_raw.labels_), reverse=True))),
         "note": f"variance dominated by '{top_raw.index[0]}' ({top_raw.iloc[0] / top_raw.sum():.1%} of total variance)"},
        {"representation": "z-score (StandardScaler, fit on development)", "K": k_best,
         "avg_silhouette_in_own_space": round(silhouette_score(Z, km_z.labels_), 4),
         "cluster_sizes": "/".join(map(str, sorted(np.bincount(km_z.labels_), reverse=True))),
         "note": "each feature contributes on a comparable scale"},
    ])
    # share of records whose cluster membership agrees between the two representations.
    # Cluster numbers are arbitrary, so for K = 2 the labels are aligned by taking the better of the
    # two possible matchings (identity or swap) before counting agreement.
    agree = max(np.mean(km_raw.labels_ == km_z.labels_), np.mean(km_raw.labels_ != km_z.labels_)) if k_best == 2 else np.nan
    scal["same_assignment_share_raw_vs_z"] = round(agree, 4)
    scal.to_csv(out_dir / "kmeans_scaling_sensitivity.csv", index=False)

    # ---- data sensitivity: refit on 80% sub-samples, apply to all development rows
    rng = np.random.default_rng(seed)
    ref = km_z.labels_
    sub_rows = []
    for s in range(N_SUBSAMPLES):
        b = rng.choice(len(Z), size=int(0.8 * len(Z)), replace=False)
        kms = KMeans(n_clusters=k_best, n_init=10, random_state=seed).fit(Z[b])
        lab = kms.predict(Z)
        same = max(np.mean(lab == ref), np.mean(lab != ref)) if k_best == 2 else np.nan
        sub_rows.append({"subsample": s, "avg_silhouette_all_dev": silhouette_score(Z, lab),
                         "smaller_cluster_size": int(np.bincount(lab).min()), "same_assignment_share_vs_full": same})
    sub = pd.DataFrame(sub_rows)
    sub.to_csv(out_dir / "kmeans_subsample_sensitivity.csv", index=False)
    pd.DataFrame([{"K": k_best, "n_subsamples": N_SUBSAMPLES,
                   "silhouette_mean": round(sub.avg_silhouette_all_dev.mean(), 4),
                   "silhouette_sd": round(sub.avg_silhouette_all_dev.std(ddof=1), 4),
                   "smaller_cluster_min": int(sub.smaller_cluster_size.min()),
                   "smaller_cluster_max": int(sub.smaller_cluster_size.max()),
                   "same_assignment_share_min": round(sub.same_assignment_share_vs_full.min(), 4),
                   "same_assignment_share_mean": round(sub.same_assignment_share_vs_full.mean(), 4)}]) \
        .to_csv(out_dir / "kmeans_subsample_summary.csv", index=False)

    # ---- post-hoc diagnostic only: clusters vs diagnosis (labels never used in fitting)
    ct = pd.crosstab(pd.Series(ref, name="cluster"), pd.Series(np.where(yd == 1, "malignant", "benign"), name="diagnosis"))
    ct.to_csv(out_dir / "kmeans_posthoc_label_crosstab.csv")

    # ---- figure: SSE and silhouette vs K
    fig, ax1 = plt.subplots(figsize=(6.4, 3.4))
    ax1.plot(ksel.K, ksel.SSE, "o-", label="SSE")
    ax1.set_xlabel("K"); ax1.set_ylabel("SSE (z-scored space)")
    ax2 = ax1.twinx()
    ax2.plot(ksel.K, ksel.avg_silhouette, "s--", c="tab:orange", label="avg Silhouette")
    ax2.set_ylabel("Average Silhouette")
    ax1.set_title("Supporting K-means on development rows: K selection")
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper center"); ax1.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(fig_dir / "fig5_kmeans_k_selection.png", dpi=200); plt.close(fig)
    return k_best

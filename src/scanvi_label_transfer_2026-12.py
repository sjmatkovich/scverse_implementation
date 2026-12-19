"""
Reference-based label transfer with scVI -> scANVI -> scArches (scvi-tools 1.x).

Seurat analogue:
    anchors <- FindTransferAnchors(reference, query, ...)
    query   <- TransferData(anchors, refdata = reference$cell_type)   # or MapQuery()

Assumptions (edit the CONFIG block):
  - Both objects are AnnData (.h5ad) with RAW integer counts in .X or a layer.
  - Reference has a cell-type column and a batch/sample column.
  - Query has a batch/sample column (its own sample IDs, not reused reference IDs).
"""

import numpy as np
import pandas as pd
import scanpy as sc
import scvi
from sklearn.neighbors import NearestNeighbors

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
REF_PATH = "reference.h5ad"
QUERY_PATH = "query.h5ad"
BATCH_KEY = "sample"          # batch / sample column, present in BOTH objects
LABEL_KEY = "cell_type"       # reference labels
UNLABELED = "Unknown"         # placeholder category for unlabeled cells
N_HVG = 3000
SCVI_MODEL_DIR = "scvi_ref_model"
SCANVI_MODEL_DIR = "scanvi_ref_model"
PROB_THRESHOLD = 0.7          # below this, call a prediction "Uncertain"

scvi.settings.seed = 0

# ----------------------------------------------------------------------------
# 1. Reference: keep raw counts, select HVGs
# ----------------------------------------------------------------------------
ref = sc.read_h5ad(REF_PATH)
if "counts" not in ref.layers:
    ref.layers["counts"] = ref.X.copy()   # make sure .X really is raw counts first

sc.pp.highly_variable_genes(
    ref,
    n_top_genes=N_HVG,
    flavor="seurat_v3",       # expects raw counts
    layer="counts",
    batch_key=BATCH_KEY,
    subset=True,
)

# ----------------------------------------------------------------------------
# 2. Train scVI on the reference with scArches-friendly settings
# ----------------------------------------------------------------------------
arches_params = dict(
    use_layer_norm="both",
    use_batch_norm="none",
    encode_covariates=True,   # required for adding new query batches later
    dropout_rate=0.2,
    n_layers=2,
)

scvi.model.SCVI.setup_anndata(ref, layer="counts", batch_key=BATCH_KEY)
scvi_ref = scvi.model.SCVI(ref, n_latent=30, **arches_params)
scvi_ref.train(max_epochs=400, early_stopping=True)
scvi_ref.save(SCVI_MODEL_DIR, overwrite=True)

# ----------------------------------------------------------------------------
# 3. Initialise scANVI from scVI and train on the labels
# ----------------------------------------------------------------------------
scanvi_ref = scvi.model.SCANVI.from_scvi_model(
    scvi_ref,
    unlabeled_category=UNLABELED,
    labels_key=LABEL_KEY,
)
scanvi_ref.train(max_epochs=20, n_samples_per_label=100)
scanvi_ref.save(SCANVI_MODEL_DIR, overwrite=True)

ref.obsm["X_scANVI"] = scanvi_ref.get_latent_representation()

# Sanity check: how well does the model recover the reference's own labels?
ref_pred = scanvi_ref.predict()
print("Reference self-accuracy:", np.mean(ref_pred == ref.obs[LABEL_KEY].values))

# ----------------------------------------------------------------------------
# 4. Query: align genes, map with scArches (frozen reference, fine-tune query batches)
# ----------------------------------------------------------------------------
query = sc.read_h5ad(QUERY_PATH)
if "counts" not in query.layers:
    query.layers["counts"] = query.X.copy()

# Query batches must be NEW categories; prefix to avoid collisions with reference IDs
query.obs[BATCH_KEY] = "query_" + query.obs[BATCH_KEY].astype(str)
query.obs[LABEL_KEY] = UNLABELED

# Reorders genes to match the reference and zero-pads missing ones (logs % found)
scvi.model.SCANVI.prepare_query_anndata(query, SCANVI_MODEL_DIR)

scanvi_query = scvi.model.SCANVI.load_query_data(query, SCANVI_MODEL_DIR)
scanvi_query.train(
    max_epochs=100,
    plan_kwargs={"weight_decay": 0.0},   # keeps reference weights effectively unchanged
    check_val_every_n_epoch=10,
)

# ----------------------------------------------------------------------------
# 5. Predictions with confidence
# ----------------------------------------------------------------------------
query.obsm["X_scANVI"] = scanvi_query.get_latent_representation()

probs = scanvi_query.predict(soft=True)            # cells x classes DataFrame
query.obs["pred_label"] = probs.idxmax(axis=1).values
query.obs["pred_prob"] = probs.max(axis=1).values
p = probs.values.clip(1e-12, 1)
query.obs["pred_entropy"] = -(p * np.log(p)).sum(axis=1)

query.obs["pred_label_filtered"] = np.where(
    query.obs["pred_prob"] < PROB_THRESHOLD, "Uncertain", query.obs["pred_label"]
)

# Second, model-independent check: kNN vote and distance to reference in latent space.
# Large distances flag cells that may belong to types absent from the reference.
knn = NearestNeighbors(n_neighbors=15).fit(ref.obsm["X_scANVI"])
dist, idx = knn.kneighbors(query.obsm["X_scANVI"])
ref_labels = ref.obs[LABEL_KEY].values
knn_votes = pd.DataFrame(ref_labels[idx]).mode(axis=1)[0].values
query.obs["knn_label"] = knn_votes
query.obs["knn_mean_dist"] = dist.mean(axis=1)
query.obs["knn_agrees"] = query.obs["knn_label"] == query.obs["pred_label"]

# ----------------------------------------------------------------------------
# 6. Joint embedding for visual QC (like MapQuery + DimPlot)
# ----------------------------------------------------------------------------
ref.obs["dataset"] = "reference"
query.obs["dataset"] = "query"
query.obs["label_for_plot"] = query.obs["pred_label_filtered"]
ref.obs["label_for_plot"] = ref.obs[LABEL_KEY].astype(str)

full = sc.concat([ref, query], join="inner")   # rows keep their own obsm entries
sc.pp.neighbors(full, use_rep="X_scANVI")
sc.tl.umap(full)
sc.pl.umap(full, color=["dataset", "label_for_plot", BATCH_KEY], ncols=1, frameon=False)

# Check predictions against known markers using log-normalised counts (plotting only)
query.X = query.layers["counts"].copy()
sc.pp.normalize_total(query, target_sum=1e4)
sc.pp.log1p(query)
# sc.pl.dotplot(query, var_names=marker_dict, groupby="pred_label_filtered")

# ----------------------------------------------------------------------------
# 7. Export predictions (e.g. to add back to a Seurat object with AddMetaData())
# ----------------------------------------------------------------------------
query.obs[["pred_label", "pred_prob", "pred_entropy", "pred_label_filtered",
           "knn_label", "knn_agrees", "knn_mean_dist"]].to_csv("query_predictions.csv")
query.write_h5ad("query_mapped.h5ad")

"""
GPU version of reference-based label transfer: scVI -> scANVI -> scArches,
with RAPIDS (rapids-singlecell, cuML, CuPy) for preprocessing, kNN, neighbors and UMAP.

Where the GPU time goes:
  - scVI / scANVI / scArches training: PyTorch on the GPU (this was already true on the
    CPU-preprocessing version if a GPU was visible; here it is made explicit).
  - HVG selection, normalisation, kNN checks, neighbour graph, UMAP: RAPIDS.

Important constraint: scvi-tools needs a CPU-backed AnnData (NumPy / SciPy). Data are
moved to the GPU for RAPIDS steps and moved back before anything touches scvi-tools.

Tested assumptions: scvi-tools 1.x, rapids-singlecell 0.1x, CUDA 12, single GPU.
Seurat interconversion: use anndataR on the R side to write/read the .h5ad files.
"""

import gc

import cupy as cp
import numpy as np
import pandas as pd
import rmm
import scanpy as sc
import scvi
import torch
from cuml.neighbors import NearestNeighbors as cuNearestNeighbors
from rmm.allocators.cupy import rmm_cupy_allocator

import rapids_singlecell as rsc

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
REF_PATH = "reference.h5ad"
QUERY_PATH = "query.h5ad"
BATCH_KEY = "sample"
LABEL_KEY = "cell_type"
UNLABELED = "Unknown"
N_HVG = 3000
SCVI_MODEL_DIR = "scvi_ref_model"
SCANVI_MODEL_DIR = "scanvi_ref_model"
PROB_THRESHOLD = 0.7
BATCH_SIZE = 512          # larger minibatches use the GPU better; lower it if you run out of VRAM

scvi.settings.seed = 0

# ----------------------------------------------------------------------------
# 0. GPU memory setup
# ----------------------------------------------------------------------------
# CuPy (RAPIDS) and PyTorch share one GPU. A non-pooled RMM allocator returns memory
# when arrays are freed, so PyTorch can use it during training.
# managed_memory=True lets CuPy oversubscribe VRAM on native Linux, but is not
# supported on WSL2, so it stays False here.
rmm.reinitialize(managed_memory=False, pool_allocator=False)
cp.cuda.set_allocator(rmm_cupy_allocator)

torch.set_float32_matmul_precision("high")  # TF32 matmuls on Ampere and newer GPUs

TRAIN_KW = dict(accelerator="gpu", devices=1, batch_size=BATCH_SIZE)


def free_gpu():
    """Release cached GPU memory between the RAPIDS and PyTorch stages."""
    gc.collect()
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------
# 1. Reference: HVG selection on the GPU
# ----------------------------------------------------------------------------
ref = sc.read_h5ad(REF_PATH)
if "counts" not in ref.layers:
    ref.layers["counts"] = ref.X.copy()   # make sure .X is raw counts first

rsc.get.anndata_to_GPU(ref, convert_all=True)      # X and layers -> CuPy
rsc.pp.highly_variable_genes(
    ref,
    n_top_genes=N_HVG,
    flavor="seurat_v3",
    layer="counts",
    batch_key=BATCH_KEY,
)
rsc.get.anndata_to_CPU(ref, convert_all=True)      # back to SciPy for scvi-tools
ref = ref[:, ref.var["highly_variable"]].copy()
free_gpu()

# ----------------------------------------------------------------------------
# 2. scVI on the reference (scArches-compatible settings), GPU training
# ----------------------------------------------------------------------------
arches_params = dict(
    use_layer_norm="both",
    use_batch_norm="none",
    encode_covariates=True,
    dropout_rate=0.2,
    n_layers=2,
)

scvi.model.SCVI.setup_anndata(ref, layer="counts", batch_key=BATCH_KEY)
scvi_ref = scvi.model.SCVI(ref, n_latent=30, **arches_params)
scvi_ref.train(max_epochs=400, early_stopping=True, **TRAIN_KW)
scvi_ref.save(SCVI_MODEL_DIR, overwrite=True)

# ----------------------------------------------------------------------------
# 3. scANVI from scVI
# ----------------------------------------------------------------------------
scanvi_ref = scvi.model.SCANVI.from_scvi_model(
    scvi_ref, unlabeled_category=UNLABELED, labels_key=LABEL_KEY
)
scanvi_ref.train(max_epochs=20, n_samples_per_label=100, **TRAIN_KW)
scanvi_ref.save(SCANVI_MODEL_DIR, overwrite=True)

ref.obsm["X_scANVI"] = scanvi_ref.get_latent_representation(batch_size=BATCH_SIZE)
print("Reference self-accuracy:",
      np.mean(scanvi_ref.predict() == ref.obs[LABEL_KEY].values))

del scvi_ref, scanvi_ref
free_gpu()

# ----------------------------------------------------------------------------
# 4. Query mapping with scArches (GPU training)
# ----------------------------------------------------------------------------
query = sc.read_h5ad(QUERY_PATH)
if "counts" not in query.layers:
    query.layers["counts"] = query.X.copy()

query.obs[BATCH_KEY] = "query_" + query.obs[BATCH_KEY].astype(str)
query.obs[LABEL_KEY] = UNLABELED

scvi.model.SCANVI.prepare_query_anndata(query, SCANVI_MODEL_DIR)
scanvi_query = scvi.model.SCANVI.load_query_data(query, SCANVI_MODEL_DIR)
scanvi_query.train(
    max_epochs=100,
    plan_kwargs={"weight_decay": 0.0},
    check_val_every_n_epoch=10,
    **TRAIN_KW,
)

# ----------------------------------------------------------------------------
# 5. Predictions with confidence
# ----------------------------------------------------------------------------
query.obsm["X_scANVI"] = scanvi_query.get_latent_representation(batch_size=BATCH_SIZE)

probs = scanvi_query.predict(soft=True, batch_size=BATCH_SIZE)
query.obs["pred_label"] = probs.idxmax(axis=1).values
query.obs["pred_prob"] = probs.max(axis=1).values
p = probs.values.clip(1e-12, 1)
query.obs["pred_entropy"] = -(p * np.log(p)).sum(axis=1)
query.obs["pred_label_filtered"] = np.where(
    query.obs["pred_prob"] < PROB_THRESHOLD, "Uncertain", query.obs["pred_label"]
)

del scanvi_query
free_gpu()

# kNN check against the reference on the GPU with cuML
knn = cuNearestNeighbors(n_neighbors=15)
knn.fit(cp.asarray(ref.obsm["X_scANVI"], dtype=cp.float32))
dist, idx = knn.kneighbors(cp.asarray(query.obsm["X_scANVI"], dtype=cp.float32))
dist, idx = cp.asnumpy(dist), cp.asnumpy(idx)

ref_labels = ref.obs[LABEL_KEY].astype(str).values
query.obs["knn_label"] = pd.DataFrame(ref_labels[idx]).mode(axis=1)[0].values
query.obs["knn_mean_dist"] = dist.mean(axis=1)
query.obs["knn_agrees"] = query.obs["knn_label"] == query.obs["pred_label"]
del knn
free_gpu()

# ----------------------------------------------------------------------------
# 6. Joint neighbour graph and UMAP on the GPU
# ----------------------------------------------------------------------------
ref.obs["dataset"] = "reference"
query.obs["dataset"] = "query"
ref.obs["label_for_plot"] = ref.obs[LABEL_KEY].astype(str)
query.obs["label_for_plot"] = query.obs["pred_label_filtered"]

full = sc.concat([ref, query], join="inner")
rsc.pp.neighbors(full, use_rep="X_scANVI", n_neighbors=15)
rsc.tl.umap(full)
sc.pl.umap(full, color=["dataset", "label_for_plot", BATCH_KEY], ncols=1, frameon=False)

# Log-normalised query for marker plots (plotting only), normalised on the GPU
query.X = query.layers["counts"].copy()
rsc.get.anndata_to_GPU(query)          # X only
rsc.pp.normalize_total(query, target_sum=1e4)
rsc.pp.log1p(query)
rsc.get.anndata_to_CPU(query)
free_gpu()
# sc.pl.dotplot(query, var_names=marker_dict, groupby="pred_label_filtered")

# ----------------------------------------------------------------------------
# 7. Export
# ----------------------------------------------------------------------------
query.obs[["pred_label", "pred_prob", "pred_entropy", "pred_label_filtered",
           "knn_label", "knn_agrees", "knn_mean_dist"]].to_csv("query_predictions.csv")
query.write_h5ad("query_mapped.h5ad")   # read into Seurat with anndataR

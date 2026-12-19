# scANVI label transfer scripts (CPU and RAPIDS versions)

Two Python scripts implement reference-based cell-type label transfer with scVI -> scANVI -> scArches:

- `scanvi_label_transfer.py`: standard version (scanpy preprocessing; scvi-tools uses a GPU automatically if one is visible).
- `scanvi_label_transfer_rapids.py`: GPU version using RAPIDS (`rapids_singlecell`, cuML, CuPy) for preprocessing, kNN, neighbors and UMAP.

## 1. The Seurat parallel

Seurat's `FindTransferAnchors()` -> `TransferData()` (or `MapQuery()`, which also projects onto the reference UMAP) corresponds to training scANVI on a labeled reference, mapping the query into it with scArches, and calling `predict()`.

| Seurat | scvi-tools |
|---|---|
| Normalize and PCA the reference | Train scVI, then scANVI, on reference raw counts |
| `FindTransferAnchors()` | `prepare_query_anndata()` + `load_query_data()` + short fine-tune |
| `TransferData()` with `prediction.score.max` | `predict(soft=True)`, giving class probabilities |
| `MapQuery()` / `ProjectUMAP()` | Query latent from `get_latent_representation()`, then a joint UMAP |

The core calls:

```python
scvi_ref   = scvi.model.SCVI(ref, **arches_params); scvi_ref.train()
scanvi_ref = scvi.model.SCANVI.from_scvi_model(scvi_ref, unlabeled_category="Unknown", labels_key="cell_type")
scanvi_ref.train(max_epochs=20, n_samples_per_label=100); scanvi_ref.save("scanvi_ref_model")

scvi.model.SCANVI.prepare_query_anndata(query, "scanvi_ref_model")
scanvi_q = scvi.model.SCANVI.load_query_data(query, "scanvi_ref_model")
scanvi_q.train(max_epochs=100, plan_kwargs={"weight_decay": 0.0})
probs = scanvi_q.predict(soft=True)
```

## 2. Inputs and configuration (both scripts)

- Reference and query as AnnData `.h5ad` files with **raw integer counts** in `.X` or a `counts` layer.
- Reference: a cell-type column (`LABEL_KEY`) and a batch/sample column (`BATCH_KEY`).
- Query: a batch/sample column with its own IDs.
- A CONFIG block sets paths, column names, number of HVGs (3000), model directories and the probability threshold (0.7) for calling a prediction "Uncertain".

## 3. Steps in `scanvi_label_transfer.py`

1. **Reference preparation**: copy raw counts to `layers["counts"]`; select 3000 HVGs with `flavor="seurat_v3"` (count-based, batch-aware) and subset.
2. **scVI on the reference** with scArches-friendly settings (`arches_params`):
   - `use_layer_norm="both"`, `use_batch_norm="none"`
   - `encode_covariates=True` (required to add new query batches later)
   - `dropout_rate=0.2`, `n_layers=2`, `n_latent=30`
   - Trained with early stopping and saved.
3. **scANVI** initialized with `from_scvi_model`, trained for 20 epochs with `n_samples_per_label=100`, saved. Reports self-accuracy on the reference labels as a sanity check.
4. **Query mapping**:
   - Prefix query batch IDs (`query_...`) so they become new categories and never collide with reference IDs.
   - Set the label column to `"Unknown"`.
   - `prepare_query_anndata` reorders genes and zero-pads missing ones, logging the percentage of reference genes found.
   - `load_query_data` freezes the reference and adds query batch weights; fine-tune for 100 epochs with `weight_decay=0.0`.
5. **Predictions with confidence**:
   - `predict(soft=True)` gives a probability table; the script stores the argmax label, its probability and the entropy.
   - `pred_label_filtered` calls cells below the threshold "Uncertain".
   - A model-independent check: a 15-nearest-neighbor vote and mean distance to reference cells in the scANVI latent. Disagreement or large distances flag possible cell types absent from the reference.
6. **Joint embedding for QC**: concatenate reference and query, build neighbors on `X_scANVI`, run UMAP, and plot by dataset, label and batch. The query is log-normalized afterwards for marker dot plots (plotting only).
7. **Export**: predictions and confidence columns to `query_predictions.csv`, and the mapped query to `query_mapped.h5ad`.

## 4. Differences in `scanvi_label_transfer_rapids.py`

**Where the speedup comes from.** scVI/scANVI/scArches training is PyTorch and already uses a visible GPU. The RAPIDS version makes this explicit (`accelerator="gpu"`, `devices=1`) and uses larger minibatches (`BATCH_SIZE = 512`). RAPIDS accelerates everything around the model: HVG selection, normalization, the kNN check, the neighbor graph and UMAP. Neighbors and UMAP are usually the slowest CPU steps on large data, but training generally still dominates total time.

**Structural change.** scvi-tools requires a CPU-backed AnnData. Data are moved to the GPU with `rsc.get.anndata_to_GPU()` for each RAPIDS step and back with `rsc.get.anndata_to_CPU()` before scvi-tools sees them. A CuPy array left in `.X` or a layer will make `setup_anndata` fail.

**Step-by-step changes:**
- **GPU memory setup**: `rmm.reinitialize(managed_memory=False, pool_allocator=False)` with the RMM CuPy allocator, so memory freed by CuPy is available to PyTorch. `torch.set_float32_matmul_precision("high")` enables TF32 on Ampere and newer GPUs. A `free_gpu()` helper (`gc.collect()` + `torch.cuda.empty_cache()`) runs between stages.
- **HVG selection**: `rsc.pp.highly_variable_genes(flavor="seurat_v3", layer="counts", batch_key=...)` on the GPU, then back to CPU and subset manually.
- **Training and inference**: all `train()` calls pass `accelerator="gpu"`, `devices=1`, `batch_size=BATCH_SIZE`; `get_latent_representation()` and `predict()` use the same batch size. Models are deleted and memory freed after use.
- **kNN check**: cuML `NearestNeighbors` on CuPy float32 arrays; results converted back with `cp.asnumpy` for the label vote.
- **Joint neighbors and UMAP**: `rsc.pp.neighbors(use_rep="X_scANVI")` and `rsc.tl.umap()`; plotting still with `sc.pl.umap`.
- **Marker normalization**: `rsc.pp.normalize_total` and `rsc.pp.log1p` on the GPU, then back to CPU.

**Hardware notes (RTX 3050 under WSL2):**
- VRAM (8 GB or less) is the limit, and CuPy and PyTorch share it. If memory runs out, lower `BATCH_SIZE` first. For very large references, do HVG selection with scanpy on the CPU instead.
- WSL2 doesn't support CUDA managed-memory oversubscription, so `managed_memory=False`. On native Linux it can be `True` to let RAPIDS spill beyond VRAM.
- RAPIDS on WSL2 uses the Windows NVIDIA driver, not a Linux driver inside the distro. Use a conda/mamba environment with `rapids-singlecell` (CUDA 12 RAPIDS packages) and a CUDA 12 PyTorch build plus `scvi-tools`, so CuPy and PyTorch share the same CUDA major version. Check current install commands in the rapids-singlecell docs.

## 5. Points that are easy to get wrong (both scripts)

- **Set up the reference for mapping from the start.** Without `encode_covariates=True` and the layer-norm settings, a reference can't take new batches properly and must be retrained.
- **Query batches must be new categories**, which is why the scripts prefix them.
- **Check gene overlap.** If `prepare_query_anndata` reports under roughly 80% of reference genes found, mapping quality drops.
- **Unknown cell types aren't detected automatically.** The classifier always assigns a reference label; use the probability threshold, entropy, kNN agreement and kNN distance together.
- **Pretrained references**: if a scANVI reference built with these settings has been published (for example on the Hugging Face hub), skip the reference-training steps and point `load_query_data` at it.

## 6. Moving between Seurat and Python

Use `anndataR` on the R side: export Seurat objects (raw counts and metadata) to `.h5ad` before running the scripts, and read `query_mapped.h5ad` back into Seurat afterwards. Alternatively, read `query_predictions.csv` and add it with `AddMetaData()`. Check `anndataR` function names against the installed version, as they changed around its Bioconductor release.

## 7. Caveats

Neither script has been run in this conversation. They assume scvi-tools 1.x and recent rapids-singlecell. Worth verifying against installed versions: `n_samples_per_label`, the `predict(soft=True)` output format and `batch_size` argument, and `rsc.pp.highly_variable_genes(flavor="seurat_v3", batch_key=...)` on the GPU.

# scvi-tools compared with Seurat and Bioconductor

## 1. What scvi-tools is

scvi-tools is a scverse-adjacent PyTorch/PyTorch Lightning framework for probabilistic models of single-cell omics. Every model follows the same pattern:

```
setup_anndata  ->  train  ->  extract outputs (latent space, denoised expression, DE, predictions)
```

At the time of writing (late 2026) it is on the 1.4/1.5 release line. One third-party page listed 1.4.3 (May 2026) as stable and noted that it requires Python 3.12+, and the official reference-mapping tutorial had been last run on 1.5.0. Model namespaces (`scvi.model` vs `scvi.external`) have shifted between releases, so check the current API docs.

## 2. scVI vs scANVI

**scVI**: a conditional VAE on raw counts.
- An encoder maps a cell's counts (plus batch and other covariates) to a Gaussian posterior over a low-dimensional latent z (default about 10 dimensions).
- A decoder outputs the mean of a negative binomial or zero-inflated NB per gene, scaled by library size (observed or latent). Dispersion is per gene by default.
- It is fully unsupervised. Batch enters the decoder, so z is meant to carry biology while technical effects are explained by the covariate.

**scANVI** (Xu et al. 2021): adds a categorical cell-type variable y.
- Latent hierarchy: z2 -> (z2, y) -> z1 -> counts. A classifier q(y | z1) is trained on labeled cells, and y is marginalized for unlabeled cells, which makes it semi-supervised.
- In practice it is initialized from a trained scVI model: `SCANVI.from_scvi_model(..., unlabeled_category="Unknown")`. The docs note it usually performs better initialized this way.
- `n_samples_per_label` rebalances rare types. `predict()` returns hard labels and `predict(soft=True)` returns class probabilities.

| | scVI | scANVI |
|---|---|---|
| Supervision | None | Semi-supervised (partial labels) |
| Latent space | Shaped by reconstruction and batch only | Also shaped by labels, so types separate more cleanly |
| Label transfer | Needs a separate classifier (kNN, RF) on the latent | Built-in prediction of query labels |
| Main risk | Over- or under-mixing of batches | Imposing wrong or inconsistent labels onto the embedding |
| Cost | One training run | scVI pretraining, then scANVI training |

## 3. Reference mapping with scArches

1. Train the reference with mapping-friendly settings: `encode_covariates=True`, layer norm instead of batch norm, modest dropout.
2. `prepare_query_anndata` aligns genes, reordering them and zero-padding genes missing from the query.
3. `load_query_data` registers query batches as new covariate categories and freezes the reference weights.
4. Fine-tune only the new weights briefly (for example `weight_decay=0`).
5. Read out `get_latent_representation()` and `predict()`.

The reference is never retrained, it can be shared (including via the Hugging Face model hub), and query data are never pooled with the reference.

## 4. Advantages and disadvantages

### Advantages

**Latent space construction**
- Count likelihood, so no log-normalization or scaling is needed.
- Nonlinear batch correction, with multiple categorical and continuous covariates.
- Minibatch SGD scales to millions of cells on a GPU.
- Amortized inference: new cells are embedded with a forward pass.
- Generative decoder: denoised, batch-free expression, posterior predictive checks and uncertainty.
- Consistently among the strongest methods for complex multi-batch integration in scIB benchmarks.

**Query annotation**
- Fast, and raw reference data are not needed at query time.
- Soft probabilities allow thresholding.
- The scANVI embedding often gives cleaner type boundaries than scVI alone.

### Disadvantages

**Latent space**
- Needs raw counts and, in practice, HVG selection. Sensitive to HVG choice, n_latent, depth and seed.
- Dimensions are not interpretable (LinearSCVI is a partial exception), and distances in z have no calibrated meaning.
- If batch is confounded with biology, the covariate can absorb real signal.
- The Gaussian prior compresses continuous trajectories and can absorb rare populations.
- Embeddings from separately trained models are not comparable.
- More tuning, compute and engineering than PCA plus Harmony, or Symphony.

**Query annotation**
- Closed-set classifier: types absent from the reference are forced onto the nearest label, and probabilities tend to be overconfident. Extra checks (entropy, distance to reference neighbors, an "unknown" threshold) are needed.
- Reference label quality and granularity are inherited, including errors.
- Query data from a very different platform or context, or with poor gene overlap, map poorly.
- Fine-tuning can drift if run too long or with regularization left on.

## 5. Tools without good Seurat/Bioconductor equivalents

- **totalVI / totalANVI**: joint RNA + CITE-seq protein, separating background from foreground protein signal and denoising both. Seurat WNN integrates modalities but lacks this generative decomposition.
- **MrVI**: sample-level, multi-resolution analysis. Estimates how sample covariates (donor, disease) affect each cell neighborhood, with counterfactual comparisons and cell-state-specific DE/DA. miloR covers only part of this.
- **DestVI (with CondSCVI)**: spatial deconvolution with continuous within-type state variation, not just proportions.
- **MultiVI, PeakVI, PoissonVI, scBasset**: paired and unpaired RNA+ATAC integration and motif analysis in one probabilistic framework.
- **VeloVI**: RNA velocity with posterior uncertainty.
- **contrastiveVI**: separates case-specific variation from variation shared with controls.
- **SysVI**: integration across very different systems (species, in vitro vs in vivo).
- **ResolVI, scVIVA**: spatial segmentation error and cell-environment relationships.
- **Newer modality models**: MethylVI/MethylANVI, CytoVI, DIAGVI (mostly under `scvi.external`).
- **Framework features**: `ModelTuner` autotuning, Hugging Face model sharing, and a base-module API for custom PyTorch/Pyro models.
- **Bayesian DE** (`differential_expression`, composite hypotheses via `mode="change"` and `delta`, posterior-based FDR). Use with caution for between-sample inference, since cells can be treated as independent replicates. Pseudobulk edgeR/DESeq2/muscat remain better calibrated.
- **Solo (doublets), CellAssign (marker-based annotation)**: useful, but scDblFinder and similar R tools are comparable.

## 6. Do scVI and scANVI alter the counts?

No. The raw counts in AnnData (`X` or the counts layer) are never modified. Outputs are separate:

- **Latent representation** (`get_latent_representation()`): posterior mean of z per cell, used for clustering, neighbor graphs and UMAP.
- **Normalized expression** (`get_normalized_expression()`): the decoder's expected expression, as proportions scaled to a chosen library size, optionally rendered as one batch via `transform_batch`. These are model-based denoised values, not corrected integer counts. For zero-inflated models, the dropout component is excluded.
- **Posterior predictive samples / imputation**: simulated counts from the fitted model.
- **DE**: computed from the posterior, not from corrected values.

scANVI adds predicted labels and class probabilities.

## 7. Comparison with Seurat PCA + CCA and Harmony

**Classic Seurat CCA/anchor integration** (`IntegrateData`) does change expression. Anchors are mutual nearest neighbors in a CCA space, and per-cell correction vectors are subtracted from log-normalized data to create a corrected "integrated" assay, which PCA and clustering then use. In Seurat v5, `IntegrateLayers` with CCA or RPCA returns an integrated reduction instead and leaves expression untouched.

**Harmony** never touches expression. It runs PCA on log-normalized, scaled HVGs, then iteratively soft-clusters in PC space with a batch-diversity penalty and applies a per-cluster linear correction to the PC coordinates.

| | PCA + CCA / Harmony | scVI / scANVI |
|---|---|---|
| Input | Log-normalized, scaled data (Gaussian-like assumptions) | Raw counts with NB/ZINB likelihood, library size modeled |
| Order of operations | Reduce, then correct (or correct, then PCA) | Reduction and batch handling learned jointly |
| Correction | Linear (CCA subspace + anchor vectors; per-cluster ridge regression in Harmony) | Nonlinear, via encoder/decoder |
| Embedding | Ordered, variance-ranked PCs; elbow plots and truncation | Flat, unordered latent dimensions, normally all used |
| Reproducibility | Deterministic apart from UMAP/clustering seed | Stochastic training; seed and hyperparameter sensitivity |
| Downstream | `FindNeighbors` -> clustering on the reduction | Same, on `X_scVI` (`sc.pp.neighbors` -> Leiden) |

The clustering step itself is identical; only the embedding differs. With Harmony, PCs are computed before correction, so strong batch effects can leave structure a linear correction cannot remove. With scVI, batch is handled while the representation is learned.

**scANVI circularity:** its latent space is shaped by the labels, so clusters in it tend to agree with them and novel populations are less likely to appear. Cluster on the unsupervised scVI latent for discovery, and use scANVI for annotation.

### Reference mapping: Seurat vs scArches

**Seurat** (`FindTransferAnchors` -> `TransferData` / `MapQuery`):
- Projects the query into the reference PCA (or supervised PCA, or WNN) space and finds anchors.
- Transfers labels by anchor-weighted voting, with prediction scores. `MapQuery` also projects onto the reference UMAP.
- Query data are largely unchanged; expression can optionally be imputed from the reference.
- The reference object must be kept with its loadings and normalization.

**scArches (scVI/scANVI)**:
- The query goes through the frozen reference network; only new batch-specific weights are fine-tuned.
- Needs a short training run on raw counts, but no reference data.
- Reference embeddings stay fixed; labels come from the scANVI classifier.
- Nonlinear and generative, so denoised query expression is also available.

### Symphony

Symphony (Kang et al. 2021) is Harmony compressed into a reusable reference.

**Building the reference:** run PCA and Harmony, then save a compact summary: PCA loadings, per-gene means and SDs, Harmony centroids and the per-cluster correction model. No expression matrix is needed afterward.

**Mapping a query:**
1. Scale query genes with the reference's saved means and SDs.
2. Project onto the saved PCs.
3. Soft-assign query cells to the reference clusters.
4. Apply the cluster-weighted linear batch correction, estimated from the query's own batches, to land in the reference's Harmony space.
5. Call labels by kNN; mapping-quality scores come from distances to reference clusters.

How it differs:
- **vs Seurat anchors**: it batch-corrects the query rather than only projecting, and the reference is a small summary object.
- **vs scArches**: no training, no GPU; linear and CPU-only, scaling to millions of cells in minutes. Less able to handle large technical shifts; no generative model or count likelihood.
- **vs Harmony**: plain Harmony has no frozen-reference mode; new data must be re-harmonized together with the reference.

Limitation: query structure not captured by the reference PCs can't be represented, and it depends on the reference's HVGs and log-normalization. Available in R and in Python (`symphonypy`).

### Choosing between them

- Strong batch or platform effects, raw counts available, want a generative model or denoised expression: scVI/scANVI with scArches.
- Large, well-behaved reference, want fast, lightweight mapping without a GPU: Symphony.
- Working in Seurat and want label transfer plus UMAP projection with prediction scores: `MapQuery`.

## 8. Pseudobulk DE after scVI/scANVI

Use the **raw integer counts layer**, typically `adata.layers["counts"]` (the layer passed to `setup_anndata(layer="counts")`, untouched by training).

scVI/scANVI contribute the **groupings**, not the values: cluster on `X_scVI`/`X_scANVI`, and use scANVI predictions or cluster labels to define cell types for the pseudobulks.

**Don't aggregate model outputs.** `get_normalized_expression()` is a smoothed, library-size-scaled, optionally batch-corrected expectation whose variance isn't real biological or sampling variance. Feeding it to edgeR, DESeq2 or limma-voom breaks dispersion estimation and gives misleadingly small p-values. Log-normalized values are also unsuitable (the sum of logs is not the log of the sum).

**Workflow:**
1. Sum counts per gene within each sample x cell type (`decoupler.get_pseudobulk` in Python; `aggregateAcrossCells` or `AggregateExpression` in R).
2. Drop pseudobulks with too few cells (commonly under 10 to 30) or low total counts, and filter lowly expressed genes.
3. Run edgeR, DESeq2, pyDESeq2 or limma-voom on the summed counts; normalization (TMM, median-of-ratios) happens inside the tool.
4. Include batch or technical covariates in the design formula, because the counts are uncorrected.

If groupings come from scANVI predictions, label errors mix into the pseudobulks, so check prediction confidence and exclude low-confidence cells first.

## 9. Moving data between Seurat and scverse

Use the `anndataR` package on the R side to convert between Seurat objects and AnnData `.h5ad` files, rather than the older SeuratDisk or zellkonverter routes. Function names changed around its Bioconductor release, so check them against the installed version.

## Sources

- [scvi-tools reference mapping tutorial (1.5.0)](https://docs.scvi-tools.org/en/stable/tutorials/notebooks/multimodal/scarches_scvi_tools.html)
- [Reference mapping tutorial (1.1.0)](https://docs.scvi-tools.org/en/1.1.0/tutorials/notebooks/scrna/scarches_scvi_tools.html)
- [Reference mapping tutorial (1.2.2)](https://docs.scvi-tools.org/en/1.2.2/tutorials/notebooks/scrna/scarches_scvi_tools.html)
- [scvi-tools model listing (third-party skill page)](https://claudeskills.info/skills/k-dense-ai/scientific-agent-skills/scvi-tools/)
- [Version notes (third-party skill page)](https://skillselion.com/skills/eturkes/claude-scientific-skills/scvi-tools)

Mechanistic details, the Seurat/Harmony/Symphony comparisons and the pseudobulk guidance were written from background knowledge rather than retrieved sources. Confirm version-specific behavior (Seurat v5 `IntegrateLayers`, scvi-tools defaults) against current documentation.

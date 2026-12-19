# Variational autoencoders and how scvi-tools uses them

## 1. The plain VAE

A variational autoencoder is a latent-variable generative model for data x (here, one cell's counts):

```
z ~ p(z) = N(0, I)          # low-dimensional latent
x ~ p_θ(x | z)              # decoder: a neural network gives the parameters of a distribution
```

The true posterior p(z | x) is intractable because the decoder is nonlinear, so an approximate posterior, the **encoder**, is introduced:

```
q_φ(z | x) = N( μ_φ(x), diag σ²_φ(x) )
```

Both networks are trained together by maximizing the evidence lower bound (ELBO):

```
ELBO = E_q(z|x)[ log p_θ(x | z) ]  −  KL( q_φ(z | x) || p(z) )
        └─ reconstruction ─┘          └─ regularization ─┘
```

- The reconstruction term rewards a z that lets the decoder explain x.
- The KL term penalizes z for carrying information, pulling posteriors toward the prior.
- Gradients pass through sampling via the **reparameterization trick**: z = μ + σ ⊙ ε, with ε ~ N(0, I).
- Inference is **amortized**: one encoder serves every cell, so a new cell needs only a forward pass.

## 2. What "conditional" adds

A conditional VAE feeds side information s, a covariate known for every observation, into the networks:

```
p_θ(x | z, s)      # decoder sees s
q_φ(z | x, s)      # encoder may also see s
```

In scVI, s is the batch plus any other registered categorical or continuous covariates, encoded and concatenated to the network inputs.

The objective pushes nuisance variation into s:
- The decoder gets batch for free, so it doesn't need z to encode batch.
- The KL term charges z for every nat of information, so the cheapest solution is for z to hold only what s can't explain (cell identity and state).
- Reading out z gives a batch-aware embedding, and decoding the same z with a different s gives a counterfactual.

In scVI the **prior on z is not conditioned on s**; it stays N(0, I). This differs from the original CVAE of Sohn et al., which uses a conditional prior p(z | s). Only the decoder, and optionally the encoder, is conditional.

## 3. How scVI instantiates this

For cell n and gene g:

```
z_n   ~ N(0, I)                              # n_latent ≈ 10 by default
l_n   ~ LogNormal(μ_l(batch), σ²_l(batch))   # library size (or taken as observed)
ρ_n   = softmax( f_θ(z_n, s_n) )             # decoder output: gene proportions summing to 1
μ_ng  = l_n · ρ_ng                           # expected count
x_ng  ~ NB(mean = μ_ng, dispersion θ_g)      # or ZINB with dropout π_ng = h_θ(z_n, s_n)
```

The encoder takes log1p-transformed counts (and optionally s) and outputs the parameters of q(z | x, s). A second small encoder does the same for library size when it isn't observed. The loss is the negative ELBO:

```
−log p(x | z, s, l)  +  KL(q(z|x,s) || N(0,I))  +  KL(q(l|x,s) || p(l))
```

Design points:
- **Raw counts are the targets.** The likelihood is a count distribution, so the data being reconstructed are never normalized or logged; only the encoder input is log-transformed.
- **Library size is separated out.** The softmax makes ρ a composition and l carries sequencing depth, so z is not dominated by depth.
- **Dispersion** can be per gene, per gene and batch, per gene and label, or per cell.
- **Where s enters is configurable.** By default covariates go to the decoder. `encode_covariates=True` also feeds them to the encoder, which scArches requires. `deeply_inject_covariates` controls whether s is concatenated at every decoder layer or only the first.

## 4. Why batch removal isn't guaranteed

No loss term explicitly forces z to be independent of s; correction relies on the incentive above. So:
- If batch and biology are confounded (each condition in its own batch), the model can't separate them and may absorb biology into s.
- If the encoder sees both x and s, it can still leak batch information into z when that helps reconstruction.
- Residual batch structure in z is common with very strong technical shifts, so mixing metrics should be checked rather than assumed.

Other methods add explicit penalties (adversarial, MMD) to enforce independence; scVI deliberately doesn't.

## 5. What the conditional structure enables

- **Counterfactual, batch-free expression**: decode a cell's z with a chosen reference s via `transform_batch`, which is how `get_normalized_expression()` produces batch-harmonized values.
- **Reference mapping (scArches)**: a new batch is a new column in the conditioning vector. First-layer weight matrices gain one row per new category, the rest of the network is frozen, and only the new rows are fine-tuned. The reference weights need no change to accommodate new data.
- **Multiple covariates**: donor, technology or continuous variables can be registered and handled the same way.

## 6. scANVI as an extension

scANVI also conditions on cell-type label y, treated as a latent variable observed for some cells, following the semi-supervised M2 VAE of Kingma et al.:

```
y ~ Cat(π),   z2 ~ N(0, I),   z1 | z2, y ~ N(μ(z2, y), σ²(z2, y)),   x | z1, s, l ~ ZINB/NB
```

Labeled cells have y given, and the classifier q(y | z1) gets an extra supervised loss. Unlabeled cells marginalize over y using the classifier's probabilities. The model is conditional on batch (s, supplied) and on labels (y, observed or inferred); the classifier produces `predict()`. The latent returned by `get_latent_representation()` is z1.

## 7. Outputs, and the fact that counts are never altered

Training leaves the raw counts unchanged. Outputs are:
- **Latent** (`get_latent_representation()`): posterior mean of z, used for clustering and UMAP.
- **Normalized expression** (`get_normalized_expression()`): decoder expectation (ρ scaled to a chosen library size), optionally with `transform_batch`. Model-based and denoised, not corrected integer counts.
- **Posterior predictive samples**: counts simulated from the fitted model.
- **Bayesian DE**: computed from the posterior.

## 8. Practical caveats

- The posterior mean is a deterministic summary of a stochastically trained model, so seeds and hyperparameters affect it.
- The Gaussian prior encourages a smooth, roughly isotropic space and can squash discrete or rare structure.
- A tight KL penalty can cause the model to partly ignore z (posterior collapse), though this is less common in scVI than in text VAEs.
- Conditioning corrects only the covariates you register; unregistered technical variation remains in z.

Written from background knowledge rather than retrieved sources. The equations are simplified, and defaults such as `n_latent`, `encode_covariates` and the dispersion setting can change between versions.

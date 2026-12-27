# PanODE-Topic

Neural topic models with flow matching for single-cell data: each cell is a mixture of topics, and each topic is a list of gene weights.

Project page with an interactive illustration: <https://peterponyu.github.io/PanODE-Topic/>

Preprint:

> Fu Z. *Simplex-Constrained Neural Topic VAEs with Flow Refinement for Interpretable Single-Cell Gene-Program Discovery*. bioRxiv preprint (2026). [doi:10.64898/2026.03.26.714651](https://doi.org/10.64898/2026.03.26.714651)

The repository contains the `Topic-FM` family:
- `Topic-FM-Base`
- `Topic-FM-Transformer`
- `Topic-FM-Contrastive`
- `Topic-FM-GAT` (optional, when graph dependencies are installed)

The `Pure-VAE` family provides matched baselines.

## Repository layout

```text
PanODE-Topic/
├── models/                   # Topic-FM, Topic, and Pure-VAE implementations
├── benchmarks/               # Training, evaluation, and validation workflows
├── eval_lib/                 # Baseline wrappers and evaluation utilities
├── experiments/              # External comparison and analysis workflows
├── refined_figures/          # Figure refinement utilities
├── scripts/                  # Maintenance and workflow helpers
├── utils/                    # Shared training, data, and visualization helpers
├── src/                      # Visualization helpers
└── vcd/                      # Visual consistency diagnostics
```

## Model Families

| Model | Encoder | Prior | Flow Matching |
|-------|---------|-------|---------------|
| `Topic-FM-Base` | MLP | Dirichlet / logistic-normal | Yes |
| `Topic-FM-Transformer` | Self-attention | Dirichlet / logistic-normal | Yes |
| `Topic-FM-Contrastive` | MLP + MoCo | Dirichlet / logistic-normal | Yes |
| `Topic-FM-GAT` | GAT over kNN | Dirichlet / logistic-normal | Yes |
| `Pure-VAE` | MLP | Gaussian | No |
| `Pure-Transformer-VAE` | Self-attention | Gaussian | No |
| `Pure-Contrastive-VAE` | MLP + MoCo | Gaussian | No |

## Default Settings

| Parameter | Value |
|-----------|-------|
| Learning rate | `1e-3` |
| Batch size | `128` |
| Topics / latent dim | `10` |
| Epochs | `1000` |
| KL weight | `0.01` for Topic-FM |
| Flow warmup | `50` epochs |
| Flow weight | `0.1` |
| HVGs | `3000` |
| Max cells | `3000` |

## Running

Run the commands in the main folder of the repository.

```bash
python -m benchmarks.runners.benchmark_base --series topic --data-path <dataset-path>
python -m benchmarks.runners.benchmark_base --models Topic-FM-Transformer Pure-VAE --data-path <dataset-path>
python -m benchmarks.runners.benchmark_crossdata --datasets <dataset-key> <dataset-key>
```

## Notes

- For base or single-dataset runs, pass a local dataset with `--data-path`.
- For cross-dataset runs, `--datasets` selects configured registry keys; align your local registry/config before running those workflows.
- The benchmark registry contains the Topic-FM and Pure-VAE families.

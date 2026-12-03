# TEG-Net: Transcriptional-noise Emergent Gene Network

TEG-Net infers signed directed gene regulatory networks from cross-sectional single-cell expression. It screens candidate pairs with Graphical Lasso and scores direction by comparing residual dependence in both orientations. The HSIC ratio supplies nonnegative directional weights. The selected regression coefficients supply activation or repression signs. The direction scores depend on the local residual model and its adjustment assumptions.

For manuscript CBAC-D-26-04814, see the [benchmark reproduction guide](reproduction/README.md) for the locked environment, public input sources, seeds and scripts. The example application below uses different defaults from the manuscript benchmark.

## Architecture

```
Expression Matrix (N cells × M genes)
    │
    ├─ [Module 1] DataPreprocessor: KNN imputation for explicit missing values + min–max scaling
    │
    ├─ [Module 2] HeteroskedasticCausalInferer: EBIC Graphical Lasso → bidirectional HSIC → relative direction scores Π
    │
    ├─ [Module 3] STRREngine: Soft-mask Sequential Threshold Ridge Regression → W_global
    │
    ├─ [Module 4] OccupancyGating: optional descriptive Hill projection → activity tensor J
    │
    └─ [Module 5] NetworkVisualizer: Publication-quality figures
```

## Requirements

- Python ≥ 3.10

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Run the Pipeline

```bash
python main.py
```

Edit the `__main__` block in `main.py` to point to your expression data:

```python
INPUT_FILE = r"path/to/your/expression.csv"
OUTPUT_DIR = r"path/to/output"
```

**Input format:** CSV with cells as rows and genes as columns. Values should be non-negative expression counts.

**Output files (in `OUTPUT_DIR`):**

| File | Description |
|------|-------------|
| `TEGNet_Polarity_Matrix_Pi.csv` | Relative direction weights (M×M, row=target, col=source) |
| `TEGNet_Global_Macro_Network_W.csv` | Global signed regulatory network (M×M) |
| `TEGNet_Micro_Tensor_J.npy` | Descriptive cell-specific activity tensor (N×M×M) |
| `Visualizations/` | PNG figures: polarity heatmap, HSIC evidence, network topology, dose-response curves |

### Key Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ebic_gamma` | 0.5 | EBIC sparsity penalty — higher = sparser network (0.5–2.0) |
| `knn_k` | 15 | KNN receptive field for local variance estimation (10–30) |
| `n_hill` | 2.0 | Hill exponent for the descriptive activity projection |
| `poly_degree` | 1 | Polynomial degree for partial residual extraction (1 = linear, recommended) |

## Evaluation

After running the pipeline, evaluate the inferred network against a known ground truth:

```bash
python Evaluator.py
```

Edit `Evaluator.py`'s `__main__` block to set your ground truth and TEG-Net output paths.

## Visualization

Generate a methodology workflow figure:

```bash
python figure_methodology_flow.py
```

## License

This project is licensed under the MIT License.

# More realistic does not mean better localized

Code and per-image results for *"More Realistic Does Not Mean Better Localized: An Audit of Concept-Based Counterfactual Explanations in Diabetic Retinopathy"*.

The study asks whether making concept-based counterfactuals more realistic also brings their evidence maps closer to expert lesion annotations. In the primary analysis (ResNet-50, K = 8, five seeds) it did not: the counterfactuals moved closer to real images, while lesion alignment stayed equivalent within ±0.02 AUROC. Exploratory analyses show that the concept maps left little room for improvement in ResNet-50 and more in DenseNet-121.

## Quick start: recreate the tables and figures

No GPU and no images are needed. The per-image results are in `results/`.

```bash
pip install -r requirements.txt
python analysis/make_tables.py     # tables/*.csv: Tables 3-6, 8 and 10, and the mechanism predictions
python analysis/additional_tables.py   # exploratory Tables 7, 9 and A.1
python analysis/make_figures.py    # figures/: Figures 1-4
```

## Full pipeline

The notebooks were run on Kaggle with a T4 GPU. Each one finds its input files by name, so no paths need to be set. Run them in this order.

| Notebook | Purpose | Needs |
| --- | --- | --- |
| `01_pilot_exploratory` | Exploratory pilot, three ResNet-50 seeds | EyePACS, APTOS 2019, IDRiD |
| `02_confirmation` | Five prespecified hypotheses and robustness runs | All datasets; output of 01 to reuse its weights |
| `03_mechanism` | Proposition, predictions M1 and M2, information loss | All datasets; outputs of 01 and 02 |
| `04_densenet121_extra_seeds` | DenseNet-121 seeds 3 and 4, same protocol | All datasets |
| `05_check_lesion_masks` | Reports mask files with an alpha channel (no GPU) | IDRiD segmentation |
| `06_figure2_idrid` | Maps and images for Figure 2; checks them against stage 2 | EyePACS, APTOS 2019, IDRiD; output of 01 |
| `07_additional_analyses` | Exploratory analyses added after the main results (stage 4) | All datasets; outputs of 01, 02 and 04 |

Comments in the notebooks are in Indonesian. The hypotheses are translated in [docs/PRESPECIFIED_HYPOTHESES.md](docs/PRESPECIFIED_HYPOTHESES.md), and the result keys in [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md).

Setting `CFG.DEMO = True` runs a notebook on small synthetic images to test the code. Demo output must not be reported.

Retraining on other hardware can give slightly different weights. The files in `results/` are the runs reported in the article.

## Data

The datasets are not included. The only images here are the three IDRiD images (with lesion masks) behind Figure 2, reproduced under CC BY 4.0 from Porwal et al. (2018). See [docs/DATASETS.md](docs/DATASETS.md) for sources.

## Notes on provenance

- FCCE was reimplemented from the equations in the article, because its public repository contained no method code when this work was done.
- DenseNet-121 seeds 3 and 4 were added after the results of seeds 0 to 2 had been seen. `make_tables.py` prints both versions.
- See [CHANGELOG.md](CHANGELOG.md) for the one code change made after the reported runs.
- The code was written with the assistance of Claude (Anthropic).

## Licence

Code and numerical results: MIT, see [LICENSE](LICENSE). The images and masks in `results/figure2_idrid.npz` and `figures/Figure_2.*` come from IDRiD and stay under CC BY 4.0. The datasets keep their own terms. DDR, for example, is licensed for non-commercial use.

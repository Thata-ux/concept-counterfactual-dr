# Result files

`stage2/{arch}_s{seed}.npz` and `stage3/mek_{arch}_s{seed}.npz` hold one value per image. Keys have the form `quantity|data|method|K`. Methods that do not use concepts have K = 0. `NaN` means that the image was not eligible. These files contain no images and no image names.

## Stage 2

| Key | Meaning |
| --- | --- |
| `knn\|data\|method\|K` | Mean distance from the counterfactual to the 10 nearest real images of the target class (lower is more realistic) |
| `les\|data\|method\|K` | Lesion alignment: AUROC of the map over cells in the field of view |
| `rho\|data\|FCCE-proj\|K` | Share of the original margin that remains, \|m(x')\| / \|m(x)\| |
| `share\|DDR\|method\|K` | Share of the explanation carried by lesion-named concepts |
| `shareOD\|DDR\|method\|K` | The same for optic-disc concepts |

Data: `APTOS`, `MESS` (Messidor-2), `DDR` (DDR grading), `DDRSEG` (DDR segmentation), `IDRID`.

## Stage 3 (all on DDR segmentation)

| Key | Meaning |
| --- | --- |
| `auc\|method\|K`, `probe\|0`, `cam\|0` | Lesion alignment, recomputed |
| `aucR\|K` | Lesion alignment for each of 20 random draws of α |
| `rho\|A~B\|K` | Within-image Spearman correlation between two maps |
| `ident\|method\|K` | Largest difference between the pipeline map and the proposition, after scaling |
| `cek\|K` | Difference from stage 2 for FCCE-inst (a check, expected 0) |
| `cv_alpha\|K` | Coefficient of variation of α |

## Indonesian names

| Name in files | Article |
| --- | --- |
| `Probe terawasi` | Supervised lesion probe |
| `Konsep acak` | Random concept weights |
| `Prior lokasi` | Location prior |
| `Bobot acak` | Randomized head |
| `probe konsep` | Probe restricted to the K concept maps |
| `α acak`, `α seragam` | Random α, equal α |
| `CAM konsep` | Class activation map restricted to the concept space |

`stage2/{arch}_s{seed}.json` holds model-level metrics. `figure2_idrid.npz` holds the three IDRiD test images of Figure 2 (cropped and resized), their lesion masks, the 16 × 16 maps and the AUROC values. Source: Porwal et al. (2018), CC BY 4.0.

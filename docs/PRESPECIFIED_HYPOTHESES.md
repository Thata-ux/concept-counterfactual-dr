# Prespecified hypotheses (translated from notebook 02)

The hypotheses, thresholds and primary analysis were written into the notebook before the confirmation data were analysed. They were **not** registered publicly. The notebook version that contains them was saved on Kaggle on 15 December 2026, when the confirmatory run was started.

**Primary analysis:** ResNet-50, K = 8, five seeds. Two-level bootstrap over seeds and images, 99% confidence intervals (Bonferroni correction for five hypotheses).

| | Hypothesis | Data | Supported if |
| --- | --- | --- | --- |
| H1 | CF-T is more realistic than FCCE-inst | Messidor-2 **and** DDR | CI of the kNN distance difference is below 0 on both |
| H2 | Lesion alignment is equivalent | DDR segmentation | CI of the AUROC difference lies within ±0.02 |
| H3 | Most of the explanation does not rest on lesion concepts | DDR | Upper CI limit of the lesion-concept share (CF-T) is below 0.50 |
| H4 | FCCE-proj does not reach the boundary when the image residual is counted | Messidor-2 **and** DDR | Lower CI limit of median ρ is above 0.10 on both |
| H5 | Lesion information is in the features but not shown by the concepts | DDR segmentation | Lower CI limit of (supervised probe − FCCE-inst) is above 0.05 |

H1 and H2 were supported. H3, H4 and H5 were not.

**Mechanism predictions (notebook 03, 97.5% confidence intervals)**

- **M1:** the median within-image Spearman correlation between the CF-T and FCCE-inst maps has a lower limit above 0.90. This was not a blind prediction, because map correlations had been seen for three example images.
- **M2:** replacing the concept scalars α with random values changes mean lesion AUROC by less than ±0.02.

Both were supported.

The notebook uses the word "plausible" for the property that the article calls "realism".

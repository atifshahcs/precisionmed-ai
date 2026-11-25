# Exploratory Molecular Analysis — TCGA-PRAD

## 1. Objective

Investigate molecular heterogeneity in prostate cancer patients using RNA-seq expression profiles, dimensionality reduction and unsupervised clustering, and assess their relationship with histological cancer grade.

## 2. Dataset

| Characteristic | Value |
|---|---:|
| Patients | 468 |
| Lower-grade patients | 278 |
| High-grade patients | 190 |
| Original genes | 60,660 |
| Expression measurements | 28,388,880 |
| Invalid expression measurements | 0 |
| Protein-coding genes | 19,962 |
| Expression-filtered genes | 14,801 |
| Highly variable genes | 5,000 |
| Principal components | 50 |

## 3. Methodology

Gene expression preprocessing consisted of protein-coding gene selection, a minimum TPM threshold of 1.0 in at least 10% of patients, log2(TPM + 1) transformation and variance-based selection of 5,000 genes.

Principal Component Analysis was performed using mean-centered expression without variance standardization.

K-means and Ward hierarchical clustering were used to investigate molecular patient subgroups.

## 4. PCA Findings

PC1 explained 19.57% of molecular variance, while PC2 explained 11.43%. Together, they accounted for 31.00% of total variance.

High-grade and lower-grade patients showed substantial overlap in the first two principal components. Partial visual separation was observed in PC3 and PC4, suggesting that grade-associated molecular information may exist outside the dominant directions of variation.

## 5. Clustering Findings

K-means identified two molecular groups primarily separated along PC1.

| Cluster | Lower grade | High grade |
|---|---:|---:|
| Cluster 0 | 59.41% | 40.59% |
| Cluster 1 | 59.40% | 40.60% |

The clusters exhibited negligible differences in cancer grade prevalence.

Hierarchical clustering identified two groups containing 387 and 81 patients, respectively.

## 6. Molecular Characterization

Genes distinguishing the K-means clusters included LTF, OLFM4, TGM4, CD177, MYLK, KRT5, MYH11, HSPG2 and TP63.

Several of these genes are associated with epithelial, stromal, smooth muscle and immune-related biological processes.

These observations motivate the hypothesis that dominant molecular variation may reflect differences in tissue cellular composition rather than histological cancer grade.

## 7. Limitations

- The dataset contains substantially more molecular features than patients.
- Bulk RNA-seq does not directly distinguish individual cellular populations.
- Molecular clusters have not been independently validated.
- Cluster-associated genes were selected using the same data used to construct the clusters.
- Tumor purity and cellular composition remain unverified biological hypotheses.
- Exploratory PCA and clustering do not establish predictive classification performance.
- Full-cohort exploratory preprocessing artifacts must not be reused for predictive evaluation.

## 8. Conclusion

Unsupervised molecular analysis identified expression differences that were largely unrelated to histological cancer grade in the selected K-means solution.

Partial visual separation in later principal components supports further investigation using supervised classification.

Subsequent experiments will evaluate regularized Logistic Regression, supervised gene selection and XGBoost using leakage-controlled validation.

The molecular findings will also provide research questions for evidence-grounded multi-agent literature analysis.
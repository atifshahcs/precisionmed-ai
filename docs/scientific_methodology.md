
# Scientific Methodology

## Research question
Which genes are associated with high-grade prostate
cancer, and can molecular expression data predict
the selected clinical phenotype?

## Dataset
TCGA-PRAD from the NCI Genomic Data Commons.

## Candidate inputs
- RNA-seq gene-expression measurements
- Patient and sample identifiers
- Gene annotations

## Candidate target
High-grade versus lower-grade prostate cancer,
subject to real clinical label availability.

## Data quality requirements
- Verify sample and patient identifiers
- Check missingness and duplicate records
- Inspect label coverage and class balance
- Document exclusions and sample counts

## ML methodology
1. Patient-level train/test separation
2. Training-only preprocessing
3. Training-only feature selection
4. Logistic regression baseline
5. XGBoost classifier
6. Cross-validation on training data
7. Final held-out test evaluation

## Evaluation metrics
- AUROC
- Balanced accuracy
- Precision
- Recall
- F1 score

## Interpretation
Use SHAP and supporting scientific literature.

## Scientific limitations
Associations are not causal evidence.
Predictive results are not clinical recommendations.
External validation is outside the initial scope.

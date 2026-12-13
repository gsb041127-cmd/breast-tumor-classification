# Breast Tumor Classification

**Author:** SHENGBEI GUAN

## Project Objective

This project compares logistic regression and a multilayer perceptron
(MLP) for classifying breast tumor samples as benign or malignant. It
examines whether the MLP identifies more malignant samples than the
logistic regression baseline on the same held-out test set.

## Dataset

The [Wisconsin Diagnostic Breast Cancer dataset](https://doi.org/10.24432/C5DW2B)
contains 569 samples and 30 numerical features. There are 357 benign
samples and 212 malignant samples. The notebook loads the dataset
through scikit-learn and encodes malignant samples as 1 and benign
samples as 0.

## How to Reproduce the Experiment

1. Download `Breast_Cancer_Classification.ipynb` from this repository.
2. Open Google Colab and upload the notebook.
3. Select **Runtime > Run all**. The notebook uses scikit-learn,
   pandas, and matplotlib. A GPU is optional.
4. The notebook loads the dataset, trains both models, prints the
   evaluation metrics, and generates `confusion_matrices.png`.

The experiment uses a stratified 80/20 split with random seed 42,
resulting in 455 training samples and 114 test samples. Both models
use the same five stratified cross-validation folds and standardize
features within their training pipelines. The MLP has two hidden
layers with 32 and 16 units. After cross-validation, both models are
refitted on the full training set and evaluated on the held-out test set.

## Key Results

Both models achieved a mean malignant-class recall of 95.3% in
five-fold cross-validation.

| Held-out test metric | Logistic Regression | MLP |
| --- | ---: | ---: |
| Accuracy | 96.5% | 96.5% |
| Malignant recall | 92.9% | 90.5% |
| Specificity | 98.6% | 100.0% |
| ROC-AUC | 0.996 | 0.994 |
| Missed malignant samples | 3 | 4 |
| Benign samples classified as malignant | 1 | 0 |

On this test split, logistic regression detected one more malignant
sample than the MLP and produced one additional false positive.

![Test-set confusion matrices for logistic regression and MLP](confusion_matrices.png)

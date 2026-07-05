# Assignment 1: Protein Localization Sites Classification

This project implements a multi-class machine learning classification pipeline in Julia to predict the cellular localization sites of Escherichia coli (E. coli) proteins. It compares custom-built Artificial Neural Networks (ANN) with popular machine learning classifiers wrapped from Scikit-Learn (SVM, Decision Tree, and kNN).

## Project Overview

The objective is to classify E. coli proteins into their respective cellular localization sites using 7 biological predictive features. Due to extreme class imbalance, three minor classes containing very few instances (omL, imS, imL) and a binary attribute (`chg`) that caused incorrect interpretations were removed from the original dataset. The classification models are trained on the cleaned and filtered dataset.

## Reorganized Folder Structure

The repository has been restructured into a clean and logical layout:

```
├── data/
│   ├── ecoli.data              # Original E. coli dataset
│   ├── ecoli copy.data         # Cleaned and filtered dataset (used for training)
│   └── ecoli.names             # Dataset metadata and attribute descriptions
├── src/
│   ├── parte1_funciones.jl     # Custom machine learning and ANN pipeline functions
│   └── parte1_prueba.jl        # Experiment scripts for running, training, and evaluating models
├── report/
│   ├── Silvosa Cuervo, Hugo.pdf # Comprehensive student project report (in Spanish)
├── README.md                   # Project documentation
└── .gitignore                  # Git untracked file configurations
```

## Features and Attributes

The dataset includes the following features:
1. **mcg**: McGeoch's method for signal sequence recognition.
2. **gvh**: von Heijne's method for signal sequence recognition.
3. **lip**: von Heijne's Signal Peptidase II consensus sequence score (binary).
4. **aac**: Discriminant analysis score of the amino acid content of outer membrane and periplasmic proteins.
5. **alm1**: Score of the ALOM membrane-spanning region prediction program.
6. **alm2**: Score of the ALOM program after excluding putative cleavable signal regions from the sequence.

### Target Classes
* **cp** (cytoplasm)
* **im** (inner membrane without signal sequence)
* **pp** (periplasm)
* **imU** (inner membrane, uncleavable signal sequence)
* **om** (outer membrane)

## Implementation Details

The pipeline is implemented from scratch (except for Scikit-Learn wrappers and standard utilities) in Julia:

### 1. Data Preprocessing
* **One-Hot Encoding**: Handled via custom `oneHotEncoding` functions which support binary classification output matrices or multi-class boolean matrices.
* **Normalization**: Custom functions for Min-Max normalization (scaling values between 0 and 1) and Zero-Mean normalization (Standardization).

### 2. Evaluation Metrics
* **Accuracy**: Custom multi-signature functions that accept combination patterns of continuous reals and boolean arrays.
* **Confusion Matrix & Classification Metrics**: Custom functions to calculate the confusion matrix, Sensitivity, Specificity, PPV (Positive Predictive Value), NPV (Negative Predictive Value), and F1 Score. The system supports both **Weighted** and **Macro** averaging methods for multi-class tasks.

### 3. Artificial Neural Network (ANN)
* **Model Creation**: Custom function `buildClassANN` to construct Dense layer chains using the Flux library, dynamically handling binary output (with Sigmoid activations) and multi-class output (using Softmax activations).
* **Model Training & Early Stopping**: Custom function `trainClassANN` that supports train/validation/test splits, calculating loss history and performing early stopping when validation loss stops improving.
* **One-vs-All Classifier**: Implemented via a custom `oneVSall` function which trains binary ANNs for each class and aggregates the class membership predictions using a Softmax strategy.

### 4. Cross-Validation & Scikit-Learn Classifiers
* **Stratified K-Fold Cross-Validation**: Implemented via custom `crossvalidation` functions to maintain class ratios across folds.
* **Scikit-Learn Wrappers**: Model comparison framework implemented in `modelCrossValidation` allowing validation and comparative tests for:
  * Custom **ANN** architectures
  * Support Vector Machines (**SVM**) with custom kernels (e.g., RBF) and regularization parameter `C`
  * **Decision Trees** with maximum depth constraints
  * k-Nearest Neighbors (**kNN**) with configurable neighbor counts

## Requirements

To run the codebase, you need the [Julia Programming Language](https://julialang.org/) installed along with the following packages:
* `Flux`
* `Plots`
* `ScikitLearn`
* `Statistics`
* `DelimitedFiles`

## Usage Instructions

To execute the experiment scripts, open a terminal in the project's root folder (`Silvosa Cuervo, Hugo  (74,71-100)`) and run:

```bash
julia src/parte1_prueba.jl
```

The script will automatically load the data, run K-Fold cross-validation, print the confusion matrices and performance metrics for the custom ANN, and execute comparative tests using the Scikit-Learn classifiers.

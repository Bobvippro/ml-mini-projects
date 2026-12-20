(chatgpt=))))
# Titanic Survival Prediction

## Project Overview

This project aims to predict whether a passenger
survived the Titanic disaster using supervised
machine learning and the Titanic dataset.

It is my first hands-on machine learning project
after completing Module 1 of the Inria
Scikit-learn MOOC.

## Objectives

- Understand and explore a real-world dataset.
- Handle missing values and categorical features.
- Build preprocessing pipelines to prevent data leakage.
- Compare classification models using cross-validation.
- Evaluate the selected model on a held-out test set.

## Dataset

The dataset contains 891 passenger records.
The target variable is `Survived`:

- 0: Did not survive
- 1: Survived

### Selected Features

| Feature | Description |
| --- | --- |
| Pclass | Passenger ticket class |
| Sex | Passenger gender |
| Age | Passenger age |
| SibSp | Number of siblings and spouses aboard |
| Parch | Number of parents and children aboard |
| Fare | Ticket fare |
| Embarked | Port of embarkation |

PassengerId, Name, Ticket, and Cabin were excluded
from the initial model to simplify feature processing.

## Methodology

1. Data loading and exploration
2. Train-test split (80/20)
3. Feature selection
4. Data preprocessing
5. Pipeline construction
6. Model comparison using 10-fold cross-validation
7. Final model training and evaluation

## Data Preprocessing

### Numerical Features

- SimpleImputer (median strategy)
- StandardScaler

### Categorical Features

- SimpleImputer (most frequent strategy)
- OneHotEncoder

Both preprocessing pipelines were combined using
ColumnTransformer and integrated with the classifiers
using a scikit-learn Pipeline.

## Models

- Dummy Classifier (baseline)
- Logistic Regression
- K-Nearest Neighbors (KNN)

## Results

| Metric | Result |
| --- | --- |
| Selected model | K-Nearest Neighbors |
| Number of neighbors | 5 |
| Training samples | 712 |
| Test samples | 179 |
| Test accuracy | 82.12% |

## Limitations

- Feature engineering and hyperparameter tuning
  have not yet been explored.
- Accuracy is the primary evaluation metric.
- An initial cross-validation experiment used the
  full dataset, which may limit the independence
  of the final test evaluation if it influenced
  model selection.

## Future Improvements

- Extract passenger titles from names.
- Create family size and cabin availability features.
- Explore additional classification models.
- Perform hyperparameter tuning.
- Evaluate models using precision, recall, and F1-score.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Jupyter Notebook

## Learning Resource

[Inria Scikit-learn MOOC](https://inria.github.io/scikit-learn-mooc/)

## Project Status

Initial version completed.

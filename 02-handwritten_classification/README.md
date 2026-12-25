# Mini Project 02 – Medical Insurance Cost Prediction

## 1. Objective

Predict medical insurance costs using machine learning regression models. This project applies concepts from Module 2 of the Inria Scikit-learn MOOC, focusing on model evaluation, overfitting, underfitting, and hyperparameter tuning.

## 2. Dataset

- Source: Medical Cost Personal Datasets (Kaggle)
- Target: `charges`
- Task: Regression

## 3. Workflow

- Load the dataset using Pandas and Pathlib.
- Perform exploratory data analysis (EDA).
- Split the dataset into training and test sets.
- Build preprocessing and model pipelines.
- Compare models using cross-validation.
- Analyze overfitting and underfitting using validation curves.
- Select suitable hyperparameters.
- Evaluate the final model on the test set.

## 4. Model Evaluation

MAE (Mean Absolute Error) is used as the primary evaluation metric.

Cross-validation configuration:
- Method: ShuffleSplit
- Number of splits: 40
- Validation size: 20%
- Scoring: `neg_mean_absolute_error`

### Cross-Validation Results

| Model | Train MAE | Validation MAE |
|---|---:|---:|
| Dummy Regressor | 8263.55 | 8356.96 ± 635.20 |
| Linear Regression | 4213.05 | 4265.91 ± 206.29 |
| KNN (k = 5) | 2945.96 | 3693.89 ± 258.21 |

KNN achieves the lowest validation MAE despite showing a larger training-validation gap than Linear Regression.

## 5. Hyperparameter Tuning

A validation curve is used to evaluate different values of `n_neighbors`.

- k = 1: Strong overfitting.
- k = 2: Low validation MAE with reduced overfitting compared to k = 1.
- Larger k: Increasing bias and decreasing predictive performance.

Based on these observations, `n_neighbors = 2` is selected for the final KNN model.

## 6. Test Set Results

| Model | R² | MAE |
|---|---:|---:|
| KNN (k = 2) | 0.7632 | 0.7836 |
| Linear Regression | 0.7836 | 4181.19 |

Although Linear Regression achieves a higher R², this does not necessarily mean it is the better model. R² is based on squared errors, while MAE measures average absolute error.

Since MAE is the primary evaluation metric throughout this project, model selection remains based on cross-validation MAE.

## 7. Conclusion

KNN is selected based on its cross-validation performance. The validation curve demonstrates the trade-off between bias and variance.

This project shows that reducing overfitting does not necessarily improve generalization. Model selection should be based on validation performance and consistent evaluation metrics.

## 8. Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Jupyter Notebook
- Pathlib

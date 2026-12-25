Mini Project 02 – Medical Insurance Cost Prediction
1. Objective
Predict individual medical insurance costs using machine learning regression models. This project applies concepts from Module 2 of the Inria Scikit-learn MOOC, focusing on model evaluation, overfitting, underfitting, and hyperparameter selection.
2. Dataset
- Source: Medical Cost Personal Datasets (Kaggle).
- Target: Medical insurance charges (charges).
- Task: Regression on tabular data.
3. Workflow
1. Load the dataset using Pandas and Pathlib and perform exploratory data analysis (EDA).
2. Split the dataset into training and held-out test sets.
3. Build preprocessing steps and combine them with each model using a Pipeline.
4. Compare Dummy Regressor, KNN Regressor, and Linear Regression using cross-validation.
5. Use a validation curve to explore n_neighbors from 1 to 100, then narrow the search to 1–20.
6. Train the selected model on the full training set and evaluate it on the held-out test set.
4. Model Evaluation
Mean Absolute Error (MAE) is the primary evaluation metric. Cross-validation uses ShuffleSplit with 40 splits and a validation size of 20%.
Cross-Validation Results Before Tuning
Model	Train MAE	Validation MAE (mean ± std)
Dummy Regressor (median)	8,263.55	8,356.96 ± 635.20
Linear Regression	4,213.05	4,265.91 ± 206.29
KNN Regressor (k = 5)	2,945.96	3,693.89 ± 258.21
KNN achieves the lowest validation MAE despite having a larger gap between training and validation performance than Linear Regression.
Validation Curve
- At k = 1, the training MAE is nearly zero, indicating strong overfitting.
- At k = 2, the validation MAE is among the lowest observed, while the training-validation gap is smaller than at k = 1.
- As k increases, both training and validation MAE tend to increase, suggesting higher bias.
Based on these observations, k = 2 is selected for the final KNN evaluation.
Test Set Results
Model	R²	MAE
KNN (k = 2)	0.7632	—
Linear Regression	0.7836	4,181.19
The KNN test MAE has not yet been recorded in this table.

Linear Regression achieves a higher R² than KNN, but R² and MAE measure prediction errors differently. Since MAE was selected as the primary metric, model selection remains based on cross-validation MAE.
5. Conclusion
KNN is selected based on its cross-validation performance under MAE. The validation curve helps identify a suitable hyperparameter range and illustrates the bias-variance trade-off.

This project demonstrates that reducing overfitting does not necessarily improve predictive performance. Reliable model selection requires consistent evaluation metrics and a held-out test set that is not used during hyperparameter tuning.
6. Technologies Used
- Python
- Pandas and NumPy
- Matplotlib
- Scikit-learn
- Jupyter Notebook
- Pathlib

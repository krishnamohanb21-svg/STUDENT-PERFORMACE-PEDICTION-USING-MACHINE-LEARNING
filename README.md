# STUDENT-PERFORMACE-PEDICTION-USING-MACHINE-LEARNING

# 1. Introduction

Student performance is influenced by a combination of academic, attendance, family and personal factors. Teachers may find it difficult to consider all these factors consistently for every learner. 
This project explores whether historical student records can be used to estimate a student’s final examination grade before the result is known. The submitted project proposal, titled Student Performance Prediction Using Machine Learning, describes an early-warning use case: identify learners who may need additional support so that teachers can arrange mentoring, extra classes or other interventions in time .
The work uses a supervised machine-learning regression approach. The target is G3, the numeric final grade. The available predictors include earlier grades (G1 and G2), absences, age, parental education, family information and other categorical background fields.


# 2. Problem Statement 

Student academic performance is influenced by several factors, such as study habits, family background, parental education, school support, and attendance.
In many educational institutions, identifying students who may perform poorly in examinations at an early stage is challenging.
Therefore, this project focuses on developing a machine learning model that analyses student-related data and predicts their final examination marks.
The prediction can help teachers identify students who may need additional academic support and take appropriate steps to improve their performance.
Why machine learning is suitable
• It can consider several student attributes together rather than relying on one factor.
• It learns relationships from previously recorded examples with known outcomes.
• It can be retrained when additional student records become available.
• Predictions can be used as an additional signal for support planning, not as a replacement for teacher judgement.


# 3. Dataset Description 

The dataset contains 100 student records and 21 columns. All 100 records have values in every column.

<img width="885" height="337" alt="image" src="https://github.com/user-attachments/assets/44fb052f-7f86-4543-9049-f7e38894c9cc" />


# 3.1  Features of the Dataset 

<img width="941" height="537" alt="image" src="https://github.com/user-attachments/assets/3f56cc11-c1c9-4a6c-97a9-b3b2c11fc80b" />


# 3.2 Descriptive statistics

The average age is 18.66 years and average absences are 14.54. The average grades are G1 = 9.21, G2 = 9.96 and G3 = 9.92, each on the dataset’s 0–20 scale.

# 4 Data Preprocessing 

1) Load and Inspect : Read the CSV, inspect the first and last records ,database dimensions, data types and descriptive statistics. 
2) Missing Values: Check every column. The check returned zero missing values. It demonstrates mean imputation for G1 , median imputation for G2 and mode-based handling for sex, but these operations did not change the submitted data because no values were missing.
3) Duplicates and Outliers: The duplicate check returned zero. An inter-quartile-range check reported zero outliers for the numeric columns age, Medu,Fedu absences,G1,G2 and G3.
4) Remove Identifier: Drop the name column because it identifies a student rather than providing a generalizable  predictive measurement.
5) Binary Encoding: Convert sex, address famsize, Pstatus and the yes/no fields schoolup, famsup, paid, activities, internet and romantic into numeric 0/1 values. 
6) One-hot encoding : Expand Mjob, Fjob and guardian into indicator columns using drop_first=True.
7) Scaling: It standardizes the numeric predictors using the training-set mean and standard deviation only; the later model-comparison steps use the encoded data without scaling.

# 4.1  Data Leakage Control 

The data is split into 80 training rows and 20 test rows before calculating standardization statistics. The training mean and standard deviation are then applied to both sets. This is the correct order for avoiding leakage from the test set into scaling.

Reproducibility note: The preprocessing stage uses a NumPy random permutation with seed 42, while the modeling and evaluation stages use scikit-learn train_test_split with random_state=42. These procedures can produce different train/test membership; the reported model metrics below are taken from the final evaluation, which contains the clearest consolidated results.

# 5 Exploratory Data Analysis

Exploratory Data Analysis (EDA)is a vital phase in data analysis involving the examination and visualization of data to uncover patterns ,trends, and insights.in the context of an Airbnb data analysis project, EDA allows researchers to gain a Comprehensive understanding of the dataset's characteristics, distribution and relationships between variables. Through techniques such as summary stastics, data visualization ,and correlation analysis, EDA sets the stage for further investigation and hypothesis testing, uiding subsequent analytical decisions.


  #   1)  Which Student scores highest in the G1 ?

# Ans 1 

# CODING
      
       name = df.groupby('name')['G1'].mean().idxmax()
       print("Highest Marks in G1",name)     

# OUTPUT

<img width="923" height="28" alt="image" src="https://github.com/user-attachments/assets/79cf44e6-b242-4205-a689-4163e77e3b71" />


#  2) Which Student Scores Lowest in the G2 ?

# CODING
       
        name = df.groupby('name')['G2'].mean().idxmin()
print("Lowest Marks in G2",name)


# OUTPUT

<img width="940" height="33" alt="image" src="https://github.com/user-attachments/assets/1d0f9d22-7675-429e-9769-745935e68c03" />


#  3) Which Student Scores Highest in the G3 ?


# CODING

name = df.groupby('name')['G3'].mean().idxmax()
print("Highest Marks in G3",name)


# OUTPUT

<img width="940" height="23" alt="image" src="https://github.com/user-attachments/assets/8b5d0a88-c673-43cb-9b75-5aa93d4aa05f" />



#  5.1 Virtualization of the Exploratory Data Analysis

# Top 10 students by G1:

<img width="1015" height="381" alt="image" src="https://github.com/user-attachments/assets/36da34ee-0e65-4824-b33a-4338f4c187ab" />


Seven of the top 10 students scored 20 in G1 (Aarav, Ishita, Ansh, Akshay, Mira, Veer and Kiara), while Kabir, Laksh and Riya scored 19.


# Top 10 students by G2:

<img width="836" height="413" alt="image" src="https://github.com/user-attachments/assets/94334c6b-5b4a-44d8-bcb5-64210d23b845" />


Six of the top 10 students scored 20 in G2 and the other four scored 19.


# Top 10 students by G3:

<img width="940" height="434" alt="image" src="https://github.com/user-attachments/assets/27412dc2-b6e0-46d5-b90c-aab8d9a73fd9" />


The histogram shows that nine of the top 10 students had an average G3 score of about 20, while one had about 19.


# Top 10 students by absences:

<img width="940" height="378" alt="image" src="https://github.com/user-attachments/assets/d81c99a8-8446-452a-b424-6771f48f5f89" />


Arjun, Myra and Meera had the highest average absences (29), followed by Jay, Shaurya and Payal (28). Sanya, Siddharth, Navya and Shivansh each had 27.


# Correlation analysis:

<img width="940" height="380" alt="image" src="https://github.com/user-attachments/assets/9c3a7460-69de-4b58-83af-714912ab120f" />

In this dataset, correlations between the numeric predictors and G3 are weak. Age has the largest positive correlation among the displayed predictors (about 0.17), while mother's education has a negative correlation of about -0.23. G1 and G2 are also weakly and slightly negatively correlated with G3. These results should not be interpreted as causal relationships.



# 6. Model Development

As the target variable, G3, is numeric, the problem was treated as a regression task. The input feature matrix, X, was constructed by excluding the variables name and G3 from the dataset. The categorical variables were subsequently transformed into numerical form using one-hot encoding.


<img width="982" height="356" alt="image" src="https://github.com/user-attachments/assets/b40c8b7d-0d65-4289-9487-218be409e0e2" />

The Decision Tree model was configured with a maximum depth of 4 (max_depth=4), while the Random Forest model comprised 300 estimators. A fixed random state of 42 (random_state=42) was applied to both models to ensure reproducibility. Although the project proposal identified Logistic Regression as a potential model, regression algorithms were employed in the implementation because the chosen target variable, the final score, is numeric.


# 7. Training and Prediction 

The dataset was split into 80 training records (80%) and 20 test records (20%) using train_test_split with random_state=42. Each model was fitted on the training set and then used to predict G3 for the held-out test set. A baseline mean predictor was also included in the evaluation.
The actual and predicted values were displayed for the first 10 test records. The predictions can differ substantially from the actual grades, illustrating that individual estimates are uncertain. The Random Forest model achieved a training R² of 0.863 but a test R² close to zero, a gap that is consistent with overfitting on this small dataset.


# 8. Model Evaluation 

# The test-set results are presented below. MAE and RMSE are measured in grade points, with lower values indicating better performance. R² indicates the proportion of variation explained relative to a mean-based reference, with negative values indicating worse performance than that reference.


<img width="820" height="242" alt="image" src="https://github.com/user-attachments/assets/36cc102c-c897-45a3-852a-a3e99406cee9" />


<img width="940" height="573" alt="image" src="https://github.com/user-attachments/assets/71273eb9-9e42-42b8-ac5a-7aaea8e286ae" />



Test-Set Interpretation: Among the three trained models, the Random Forest demonstrated the best performance on this test split, with a Mean Absolute Error (MAE) of 4.877 and a Root Mean Squared Error (RMSE) of 5.858. However, its R² value of only 0.003 indicates that it explains almost none of the variation in the test grades. Furthermore, both the Linear Regression and Decision Tree models performed worse than the mean baseline across all reported metrics.


# Five-fold cross-validation provides a more stable check by repeating training and validation across five folds. The reported mean results are:


<img width="802" height="235" alt="image" src="https://github.com/user-attachments/assets/e9257161-c75a-413a-9867-e2cef6a72d54" />


The cross-validation results alter the interpretation of the model's performance. On average, the Random Forest did not outperform the baseline, recording a higher MAE (5.552 compared with 5.482) and a lower R² (-0.055 compared with -0.024). This indicates that the apparent improvement observed on the single test split is not consistent across folds. Consequently, the model is not yet sufficiently reliable to support operational decisions regarding students at risk.


# 9. Conclusion

This project established a complete machine learning workflow for predicting students' final grades (G3), from data inspection and preprocessing through to model training and evaluation. Of the three trained models, the Random Forest produced the lowest error on the test set. However, cross-validation showed that it did not consistently outperform a simple mean baseline, indicating that its predictive ability is limited. It is therefore concluded that, although the experimental pipeline functions as intended, the current dataset and models are not adequate for reliable grade prediction.


# 10. Future Scope

1. A larger and more representative dataset should be collected across multiple classes, academic terms or schools, with its source and collection process clearly documented.
2.	Real longitudinal records should be used. All predictors should be available before the final examination, and information that would not be known at the time of prediction should be excluded.
3. Data quality, unusual values, the distribution of the target variable and possible artefacts of data generation should be thoroughly investigated.
4. Models should be tuned using cross-validation, and additional approaches, such as regularised regression and gradient boosting, should be compared within a consistent evaluation pipeline.
5. Feature importance and prediction errors should be assessed across relevant student groups, while ensuring that privacy is protected and that potential unfair bias is examined.
6.	If the objective is the early identification of students at risk, a pass/fail or risk threshold should be defined and validated, and recall, precision and F1-score should be evaluated for the at-risk group.
7. A simple teacher-facing dashboard should be developed only after the model has demonstrated reliable performance. It should communicate uncertainty, and its predictions should serve as prompts for supportive review rather than as labels applied to students.








































       


















# Kaiburr Assessment - Task 5: Data Science - Text Classification

## 🚀 Project Overview

This repository contains a Jupyter Notebook (`.ipynb`) that performs a complete, end-to-end text classification project as required by Task 5. The objective is to build and evaluate a machine learning model capable of classifying consumer financial complaints into one of four predefined categories based on the narrative text.

The project follows the standard data science workflow, from initial data exploration and cleaning to model training, comparison, and final prediction, demonstrating a comprehensive understanding of Natural Language Processing (NLP) and classification techniques.

---

## 🛠️ Technology Stack & Environment

* **Environment:** Google Colab (Jupyter Notebook)
* **Language:** Python
* **Core Libraries:**
    * **Pandas:** For data loading, manipulation, and cleaning.
    * **Matplotlib & Seaborn:** For data visualization and exploratory data analysis.
    * **NLTK (Natural Language Toolkit):** For essential text pre-processing tasks like tokenization and stop word removal.
    * **Scikit-learn:** For the entire machine learning workflow, including data splitting, text vectorization (TF-IDF), model training, and performance evaluation.

---

## ⚙️ Methodology & Workflow

The project was executed by following the six key steps outlined in the assessment.

1.  **Explanatory Data Analysis (EDA) & Feature Engineering:**
    * The raw dataset was loaded directly from the source URL into a Pandas DataFrame.
    * Initial analysis revealed the need to handle missing values and filter for the four target product categories.
    * A key data cleaning step involved correcting an outdated category name (`Credit reporting, repair, or other` to `Credit reporting`) to match the live dataset.
    * A bar chart was generated to visualize the class distribution, highlighting a class imbalance.
    * The crucial `category_id` feature was engineered by mapping the text labels to numerical IDs (0-3).

2.  **Text Pre-processing:**
    * A function was created to clean the raw complaint text. This involved converting text to lowercase, removing all punctuation and numbers, tokenizing the text into individual words, and filtering out common English "stop words" (e.g., "the", "is", "a").

3.  **Model Selection & Preparation:**
    * The cleaned text was converted into a numerical format using the **TF-IDF (Term Frequency-Inverse Document Frequency)** vectorization technique. This method scores words based on their importance to a specific complaint, not just their frequency.
    * Two powerful and suitable models for text classification were selected: **Logistic Regression** and **Multinomial Naive Bayes**.
    * The dataset was split into an 80% training set and a 20% testing set to ensure unbiased evaluation.

4.  **Model Performance Comparison:**
    * Both models were trained on the same TF-IDF vectorized training data.
    * Their performance was evaluated on the unseen test data using standard metrics like **Accuracy**, **Precision**, **Recall**, and **F1-Score**. Logistic Regression showed slightly superior performance, especially in the F1-score for minority classes.

5.  **Model Evaluation:**
    * The chosen model, **Logistic Regression**, was further evaluated using a **Confusion Matrix**. This visualization provided deeper insights into the model's specific error patterns (i.e., which categories it tended to confuse with each other).

6.  **Prediction:**
    * A final prediction function was built to simulate a real-world use case. This function takes a new, raw complaint string, runs it through the entire pre-processing and vectorization pipeline, and uses the trained model to output a predicted category.

---

## 📸 Project Screenshots

The following screenshots document the key outputs from each stage of the project.

### 1. Initial Data Loading & Exploration
Successful loading of the raw dataset into a Pandas DataFrame.

![Data Loading](screenshots/1-data-loading.png)

### 2. Exploratory Data Analysis (EDA)
The corrected bar chart showing the final distribution of the four target complaint categories.

![EDA Chart](screenshots/2-eda-chart.png)

### 3. Text Pre-processing Results
A "before and after" comparison demonstrating the effectiveness of the text cleaning process.

![Text Pre-processing](screenshots/3-text-preprocessing.png)

### 4. Model Performance Comparison
The statistical reports comparing the performance of the Logistic Regression and Multinomial Naive Bayes models.

![Model Comparison](screenshots/4-model-comparison.png)

### 5. Final Model Evaluation (Confusion Matrix)
The confusion matrix heatmap for the Logistic Regression model, visualizing its predictive accuracy and error types.

![Confusion Matrix](screenshots/5-confusion-matrix.png)

### 6. Live Prediction Demonstration
The final prediction function correctly classifying new, unseen complaint strings.

![Prediction Demo](screenshots/6-prediction-demo.png)
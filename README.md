

# Naive Bayes Classification Case Study on the Titanic Dataset

## 📌 Project Objective

This repository contains a machine learning case study focused on applying the **Naive Bayes classification algorithm** to build a predictive model for passenger survival on the Titanic. The primary goal is to leverage probabilistic classification techniques to model real-world categorical and numerical data, evaluate model metrics, and perform strict end-to-end data processing.

## 📊 Dataset Structure

The project utilizes the classic **"Titanic - Machine Learning from Disaster"** dataset from Kaggle. The following data tracking files are integrated and referenced verbatim in this project configuration:

* `train.csv`: The training set containing historical passanger details along with ground-truth survival data (`Survived`).


* `test.csv`: The testing feature space used to predict target responses.


* `submission.csv`: The output predictions mapping target outcomes to specific user IDs.
* `gender_submission.csv`: An example blueprint showcasing structurally correct submission formatting.

---

## 🛠️ Pipeline & Implementation Steps

### 1. Data Exploration & Overview

* Inspected data frames, structures, and missing entries using `pandas` and statistical measures.


* Combined datasets into unified pipeline sets to evaluate systemic data distribution behaviors globally.



### 2. Cleaning and Feature Engineering

* **Missing Value Imputation:** Handled missing entities dynamically across crucial decision metrics.


* **Categorical Encoding:** Transformed qualitative parameters like `Sex` (mapped to `[0, 1]`) and `Embarked` ports (mapped to `[1, 2, 3]`) into scalable numbers.


* **Continuous Binning:** Discretized numeric features such as `Age` using quantile-based categorization (`pd.qcut`) to improve probabilistic model behavior.


* **Correlation Analytics:** Utilized Pearson correlation indexing to analyze statistical feature independence—a vital architectural assumption for Naive Bayes structures.



### 3. Model Architecture & Cross-Validation

* Implemented a Gaussian Naive Bayes Classifier via `scikit-learn` (`GaussianNB`).


* Built an analytical custom `cross_validate` function to track, output, and control performance over training and validation horizons seamlessly.



```python
# Core model pipeline sample
from sklearn.naive_bayes import GaussianNB

classifier = GaussianNB()
classifier.fit(X_train, Y_train)

```

### 4. Metrics Evaluation

Evaluated classification modeling success systematically over key statistical indexes:

* **Accuracy Score**

* **Recall/Sensitivity**

* **Precision Index**


---

## 📈 Model Performance Breakdown

The validation pipeline monitors training versus validation splits to protect against overfitting, outputting the metrics transparently:

| Metric | Training Set | Validation Set |
| --- | --- | --- |
| **Accuracy** | *e.g., 0.79* | *e.g., 0.78* |
| **Recall** | *e.g., 0.75* | *e.g., 0.74* |
| **Precision** | *e.g., 0.71* | *e.g., 0.70* |

(Note: Replace sample numbers with your specific notebook run outputs).

---

## 💻 Tech Stack & Libraries

* **Core:** Python 3.8+


* **Data Wrangling:** `pandas`, `numpy`

* **Statistical Math:** `scipy`

* **Machine Learning:** `scikit-learn`

* **Visualization:** `matplotlib`, `seaborn`


---


# Scikit-learn Datasets: A Beginner's Guide

## 📌 Overview

This repository documents my journey into Machine Learning with **Scikit-learn**. It focuses on learning how to load, explore, and understand datasets using `sklearn.datasets`.

Before building machine-learning models, it is important to understand the data we work with. This project provides hands-on practice with dataset loading, feature extraction, target labels, and NumPy array indexing.

## 🎯 Learning Objectives

- Understand the purpose of `sklearn.datasets`.
- Load built-in datasets using Scikit-learn.
- Understand the difference between features (`X`) and targets (`y`).
- Explore dataset dimensions, feature names, and target labels.
- Practice NumPy indexing and slicing.
- Map numerical class labels to meaningful category names.
- Build a foundation for training and evaluating machine-learning models.

## 🌸 Dataset: Iris

The Iris dataset is a classic dataset used for learning classification in Machine Learning.

It contains measurements of three Iris flower species:

- Setosa
- Versicolor
- Virginica

Each flower is described by four numerical features.

| Feature | Description |
|---|---|
| Sepal length | Length of the sepal, in centimeters |
| Sepal width | Width of the sepal, in centimeters |
| Petal length | Length of the petal, in centimeters |
| Petal width | Width of the petal, in centimeters |

**Dataset characteristics:**

- **Samples:** 150 flowers
- **Features:** 4 numerical measurements
- **Classes:** 3 flower species
- **Task:** Multiclass classification

## 🛠️ Technologies Used

- Python
- NumPy
- Scikit-learn
- Jupyter Notebook
- pandas

## 📂 Project Structure

```text
scikit-learn-learning/
├── README.md
└── sklearn.datasets.ipynb
```



## 🚀 Getting Started

### 1. Install the required libraries

```bash
%pip install numpy scikit-learn jupyter
```

### 2. Import the required modules

```python
from sklearn.datasets import load_iris
import numpy as np
```

### 3. Load the dataset

```python
data = load_iris()

X = data.data
y = data.target

print("Dataset shape:", X.shape)
print("Target shape:", y.shape)
print("Features:", data.feature_names)
print("Classes:", data.target_names)
```

### 4. Explore the data

```python
# Display the first flower's measurements
print(X[0])

# Display the third feature of the sixth flower
print(X[5, 2])

# Display the petal length of all flowers
print(X[:, 2])

# Display the target label of the first flower
print(y[0])

# Convert a target label into a species name
print(data.target_names[y[0]])
```

## 🧠 Key Concepts Learned

### 1. Features (`X`) and Targets (`y`)

- `X` contains the input measurements used by a machine-learning model.
- `y` contains the class label associated with each flower.

### 2. Understanding Dataset Dimensions

```python
print(X.shape)
```

Output:

```text
(150, 4)
```

This means the dataset contains 150 samples and 4 features.

### 3. NumPy Indexing and Slicing

| Expression | Meaning |
|---|---|
| `X[5]` | All four measurements of the sixth flower |
| `X[5, 2]` | Third feature of the sixth flower |
| `X[:, 2]` | Third feature for all flowers |
| `y[5]` | Target label of the sixth flower |
| `data.target_names[y[5]]` | Species name of the sixth flower |

**Important:** Python indexing starts at zero.

### 4. Numerical Labels and Class Names

Scikit-learn represents the Iris species using numerical labels:

| Label | Species |
|---:|---|
| `0` | Setosa |
| `1` | Versicolor |
| `2` | Virginica |

Use `data.target_names` to convert a numerical label into its corresponding species name.

## 📚 What I Learned

Through this project, I practiced loading datasets, inspecting their structure, accessing features and labels, and understanding how data is represented before applying machine-learning algorithms.

This project is part of my ongoing journey toward becoming an AI Engineer.

## 🔮 Next Steps

- Explore other built-in Scikit-learn datasets.
- Learn about `train_test_split`.
- Train a first classification model.
- Evaluate model performance using accuracy, precision, recall, and F1-score.
- Explore synthetic datasets with `make_classification`, `make_regression`, and `make_blobs`.

## 📖 References

- [Scikit-learn: Dataset Loading Utilities](https://scikit-learn.org/stable/datasets.html)
- [Scikit-learn: Iris Dataset Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html)
- [NumPy Documentation](https://numpy.org/doc/stable/)

---

# Part 2 : 
# Scikit-learn Learning: Datasets, Data Splitting & Preprocessing

## 📌 Overview

This repository documents my journey into Machine Learning using **Scikit-learn**. The goal is to understand how to load datasets, explore data, split it into training and testing sets, and prepare it before building machine-learning models.

I use practical examples and Jupyter Notebooks to understand the fundamental concepts step by step.

## 🎯 Learning Objectives

- Load built-in datasets using `sklearn.datasets`.
- Generate artificial datasets with `make_blobs`.
- Understand features (`X`) and targets (`y`).
- Explore datasets using Pandas and NumPy.
- Visualize feature distributions with histograms.
- Split data into training and testing sets.
- Understand stratified sampling.
- Learn the basics of data preprocessing and feature scaling.

## 🛠️ Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Jupyter Notebook

---

## 1. Exploring Datasets with `sklearn.datasets`

Scikit-learn provides tools to load existing datasets and generate artificial datasets for experimentation.

### A. The Iris Dataset

The Iris dataset contains measurements of 150 flowers belonging to three species:

- Setosa
- Versicolor
- Virginica

Each flower has four numerical features.

```python
from sklearn.datasets import load_iris

data = load_iris()

X = data.data
y = data.target

print(X.shape)  # (150, 4)
print(y.shape)  # (150,)
print(data.feature_names)
print(data.target_names)
```

**Key concepts:**

- `X` contains the input features.
- `y` contains the target labels.
- `X.shape` gives the number of samples and features.
- `data.feature_names` contains the feature names.
- `data.target_names` contains the class names.

### B. Generating Artificial Data with `make_blobs`

`make_blobs()` generates artificial numerical data organized into clusters. It is useful for practicing clustering and classification concepts.

```python
from sklearn.datasets import make_blobs

X, y = make_blobs(
    n_samples=5000,
    centers=5,
    n_features=5,
    random_state=42
)

print(X.shape)  # (5000, 5)
print(y.shape)  # (5000,)
```

**Parameters:**

- `n_samples=5000`: generate 5,000 samples.
- `centers=5`: generate 5 clusters.
- `n_features=5`: give every sample 5 numerical features.
- `random_state=42`: make the generated data reproducible.

The generated `X` contains the measurements, while `y` identifies the cluster assigned to each sample.

**Important:** `n_features` defaults to `2`, so it must be set to `5` to create five features.

### C. Loading the Breast Cancer Dataset

The Breast Cancer Wisconsin dataset is a built-in dataset used for binary classification.

```python
from sklearn.datasets import load_breast_cancer

df = load_breast_cancer(as_frame=True).frame

print(df.head())
print(df.shape)
```

Using `as_frame=True` returns Pandas DataFrame objects. The `.frame` attribute combines the features and target into one DataFrame.

The dataset includes numerical measurements computed from cell nuclei images, and the target represents two classes: malignant and benign.

---

## 2. Exploring Data with Pandas

Before building a model, we need to understand the structure and quality of our data.

### A. Inspecting the Dataset

```python
df.info()
```

`info()` displays:

- The number of rows and columns.
- Column names and data types.
- The number of non-null values in each column.
- Memory usage.

```python
df.describe()
```

`describe()` provides descriptive statistics for numerical columns, including:

- `count`: number of non-missing values.
- `mean`: average.
- `std`: standard deviation.
- `min` and `max`: minimum and maximum.
- `25%`, `50%`, and `75%`: quartiles.

### B. Checking Missing Values

```python
df.isna().sum()
```

This counts missing values in each column.

`isnull()` is an equivalent alias for `isna()` in Pandas:

```python
df.isnull().sum()
```

These commands help identify missing data, but they do not automatically fix it.

### C. Visualizing Data with Histograms

A histogram shows how numerical values are distributed across intervals, called bins.

```python
import matplotlib.pyplot as plt

df.hist(figsize=(15, 6))
plt.tight_layout()
plt.show()
```

**Understanding `figsize=(15, 6)`:**

- `15` represents the figure width in inches.
- `6` represents the figure height in inches.

The size applies to the overall figure containing the histograms, not to each individual histogram.

A histogram can help us understand:

- Where values are concentrated.
- Whether a feature is approximately symmetric or skewed.
- Whether values contain extreme observations.
- Whether a feature has a narrow or wide range.

Histograms are useful for exploring data before choosing preprocessing techniques. They do not, by themselves, prove that a feature contains errors or outliers.

---

## 3. Splitting Data with `train_test_split()`

In Machine Learning, we train a model on one part of the data and evaluate it on separate data.

The purpose is to estimate how well the model performs on **unseen samples**, rather than simply measuring how well it remembers the training data.

### A. Training Set and Test Set

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)
```

**Understanding the parameters:**

- `X`: input features.
- `y`: target labels.
- `test_size=0.20`: allocate 20% of the samples to testing and 70% to training.
- `random_state=42`: make the random split reproducible.

**The four outputs:**

| Variable | Purpose |
|---|---|
| `X_train` | Features used to train the model |
| `X_test` | Features used to evaluate the model |
| `y_train` | Target labels used during training |
| `y_test` | True labels used to evaluate predictions |

For a dataset with 1,000 samples, a 30% test size gives 700 training samples and 300 test samples.

### B. Why Do We Need a Test Set?

A model may perform well on the data it has already seen but poorly on new data. This is called **overfitting** when the model learns patterns that do not generalize well.

A separate test set helps estimate how well the model generalizes to unseen samples.

The test set should not be used to fit the model or repeatedly tune it. For more reliable model selection, we can also use cross-validation on the training data.

### C. Stratified Splitting

When a classification dataset contains different proportions of classes, an ordinary random split may produce slightly different class proportions in the training and test sets.

`StratifiedShuffleSplit` helps preserve the class proportions approximately in each split.

```python
from sklearn.model_selection import StratifiedShuffleSplit

splitter = StratifiedShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

for train_index, test_index in splitter.split(X, y):
    X_train = X[train_index]
    X_test = X[test_index]
    y_train = y[train_index]
    y_test = y[test_index]
```

**Key parameters:**

- `n_splits=1`: generate one train/test split.
- `test_size=0.20`: reserve 20% for testing.
- `random_state=42`: make the split reproducible.
- `splitter.split(X, y)`: use the labels `y` to preserve class proportions.

Unlike `train_test_split()`, which can perform stratification using its `stratify` argument, `StratifiedShuffleSplit` provides a reusable splitter that can generate multiple randomized splits.

For many classification problems, the simpler approach is:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    stratify=y,
    random_state=42
)
```

---

## 4. Data Preprocessing

Data preprocessing means preparing data before training a machine-learning model.

Real-world datasets may contain missing values, inconsistent data types, categorical variables, different measurement scales, or other data-quality problems.

The appropriate preprocessing depends on the dataset and the algorithm being used.

### A. StandardScaler

`StandardScaler` standardizes each feature by subtracting its mean and dividing by its standard deviation.

\[
z = \frac{x-\mu}{\sigma}
\]

Where:

- \(x\): original feature value.
- \(\mu\): mean calculated from the training data.
- \(\sigma\): standard deviation calculated from the training data.
- \(z\): standardized value.

After standardization, each feature in the training data has approximately zero mean and unit variance, assuming the feature has nonzero variance.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

**Important:** Use `fit_transform()` on the training set and only `transform()` on the test set. This prevents information from the test set leaking into preprocessing.

StandardScaler does not guarantee positive values. Standardized values can be negative, zero, or positive.

### B. MinMaxScaler

`MinMaxScaler` scales features to a specified range. By default, that range is between 0 and 1.

\[
X_{\text{scaled}} =
\frac{X-X_{\min}}{X_{\max}-X_{\min}}
\]

The minimum and maximum are learned from the training data when using `fit()`.

```python
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

**Understanding the difference:**

- `StandardScaler`: centers features around zero and scales them to unit variance.
- `MinMaxScaler`: maps the training feature range to a specified interval, by default 0 to 1.

Values in new data can fall outside the default range if they are below or above the training minimum or maximum.

### C. Avoiding Data Leakage

Preprocessing must be fitted only on the training data.

Incorrect approach:

```python
# Do not fit the scaler on all data before splitting.
X_scaled = StandardScaler().fit_transform(X)
```

Better approach:

1. Split the data into training and test sets.
2. Fit the scaler on the training set.
3. Transform the training and test sets using the fitted scaler.

For larger projects, a Scikit-learn `Pipeline` can combine preprocessing and model training safely.

---

## 5. Key Takeaways

Through these exercises, I learned that:

- `sklearn.datasets` provides built-in and artificial datasets.
- `make_blobs()` generates clustered artificial data.
- Pandas helps inspect data, detect missing values, and calculate descriptive statistics.
- Histograms reveal the distributions of numerical features.
- `train_test_split()` separates data into training and testing sets.
- Stratified splitting helps preserve class proportions.
- `StandardScaler` standardizes features, while `MinMaxScaler` rescales them.
- Preprocessing should be fitted on training data to avoid data leakage.

## 🔮 Next Steps

- Practice handling missing values with `SimpleImputer`.
- Learn categorical encoding with `OneHotEncoder`.
- Explore feature scaling using different datasets.
- Train a classification model with `LogisticRegression`.
- Evaluate models using accuracy, precision, recall, and F1-score.
- Learn about cross-validation and Scikit-learn pipelines.

## 📚 References

- [Scikit-learn: Dataset Loading Utilities](https://scikit-learn.org/stable/datasets.html)
- [Scikit-learn: `make_blobs`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_blobs.html)
- [Scikit-learn: `train_test_split`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html)
- [Scikit-learn: `StratifiedShuffleSplit`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedShuffleSplit.html)
- [Scikit-learn: StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
- [Scikit-learn: MinMaxScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MinMaxScaler.html)
- [Pandas: DataFrame.hist](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.hist.html)

---

**Status:** Learning in progress 🚀

*Learning Machine Learning one concept at a time.*

**Status:** Learning in progress 🚀

*Learning Machine Learning one concept at a time.*

*Made By*
## EDDINARI MED

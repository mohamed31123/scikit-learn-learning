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

## 📂 Project Structure

```text
scikit-learn-learning/
├── README.md
└── sklearn_datasets_iris.ipynb
```

*The notebook filename shown above is an example; replace it with your actual filename if necessary.*

## 🚀 Getting Started

### 1. Install the required libraries

```bash
pip install numpy scikit-learn jupyter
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

**Status:** Learning in progress 🚀

*Learning Machine Learning one concept at a time.*

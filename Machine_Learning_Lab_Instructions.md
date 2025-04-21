# Machine Learning Lab: Decision Trees and Random Forests

## Overview

This lab focuses on implementing two fundamental machine learning algorithms:

1. **Decision Tree Classifier** for multi-class classification (Iris dataset)
2. **Random Forest Regressor** for continuous value prediction (California Housing dataset)

You will implement code with TODOs that provide guidance on how to complete each function. The goal is to understand the core concepts of data preprocessing, model training, and evaluation for classification and regression tasks.

## Task 1: Decision Tree Classification on Iris Dataset

### Dataset Description

The Iris dataset is a classic dataset in machine learning and contains measurements for 150 iris flowers from three different species:
- Setosa (encoded as 0)
- Versicolor (encoded as 1)
- Virginica (encoded as 2)

**Features:**
- `sepal length (cm)`: Length of the sepal in centimeters
- `sepal width (cm)`: Width of the sepal in centimeters
- `petal length (cm)`: Length of the petal in centimeters
- `petal width (cm)`: Width of the petal in centimeters

**Target Variable:**
- `species`: The species of iris (0, 1, or 2)

### Implementation Requirements

You will implement the following functions in `DecisionTree.py`:

#### 1. `load_and_prepare_data(path="iris.csv")`

**Purpose:** Load and prepare the Iris dataset for analysis and modeling.

**Steps:**
- Load the CSV file using pandas
- If 'species' column exists, encode it using LabelEncoder
- Print a confirmation message
- Return the prepared DataFrame

**Example Output:**
```
Iris dataset loaded and prepared.
```

#### 2. `explore_data(df)`

**Purpose:** Display key statistics and distributions of the dataset.

**Steps:**
- Print the class distribution (count of each species)
- For each feature, print the minimum, maximum, and mean values
- Format the output for readability

**Example Output:**
```
Class Distribution:
0    50
1    50
2    50
Name: species, dtype: int64

Feature Stats:
Sepal length (cm) - Min: 4.3, Max: 7.9, Mean: 5.84
Sepal width (cm) - Min: 2.0, Max: 4.4, Mean: 3.05
Petal length (cm) - Min: 1.0, Max: 6.9, Mean: 3.76
Petal width (cm) - Min: 0.1, Max: 2.5, Mean: 1.20
```

#### 3. `train_decision_tree(X_train, y_train, path="iris_tree_model.pkl")`

**Purpose:** Train a decision tree classifier and save the model.

**Steps:**
- Create a DecisionTreeClassifier with random_state=42
- Fit the model to the training data
- Save the model using joblib
- Print a confirmation message
- Return the trained model

**Example Output:**
```
Model trained and saved to 'iris_tree_model.pkl'
```

#### 4. `evaluate_model(model, X_test)`

**Purpose:** Evaluate the model by making predictions on test data.

**Steps:**
- Use the model to predict classes for the test data
- Print a sample of the predictions (first 10)

**Example Output:**
```
Sample Predictions: [2 1 0 2 0 2 0 1 1 1]
```

#### 5. `show_tree_depth_and_leaves(model)`

**Purpose:** Display information about the decision tree structure.

**Steps:**
- Print the depth of the decision tree
- Print the number of leaves in the tree

**Example Output:**
```
Decision Tree Depth: 5
Number of Leaves: 8
```

### Main Function

The main function should:
1. Load and prepare the data
2. Explore the data
3. Split the data into training and testing sets
4. Train the decision tree model
5. Evaluate the model
6. Show tree depth and leaves

## Task 2: Random Forest Regression on California Housing Dataset

### Dataset Description

The California Housing dataset contains information about housing in California based on the 1990 census data. Each record represents a block group in California.

**Features:**
- `MedInc`: Median income in block group
- `HouseAge`: Median house age in block group
- `AveRooms`: Average number of rooms per household
- `AveBedrms`: Average number of bedrooms per household
- `Population`: Block group population
- `AveOccup`: Average number of household members
- `Latitude`: Block group latitude
- `Longitude`: Block group longitude

**Target Variable:**
- `MedHouseVal`: Median house value in block group (in $100,000s)

### Implementation Requirements

You will implement the following functions in `Randomforest.py`:

#### 1. `load_and_prepare_data()`

**Purpose:** Load the California Housing dataset.

**Steps:**
- Use sklearn's fetch_california_housing to load the data
- Combine the features and target into a single DataFrame
- Return the prepared DataFrame

#### 2. `save_data_to_csv(df, filename="california_housing.csv")`

**Purpose:** Save the dataset to a CSV file.

**Steps:**
- Save the DataFrame to a CSV file
- Print a confirmation message

**Example Output:**
```
Dataset saved to 'california_housing.csv'
```

#### 3. `basic_overview(df)`

**Purpose:** Display basic information about the dataset.

**Steps:**
- Print the first 5 rows of the dataset
- Print the shape of the dataset (rows, columns)
- Print the column names

**Example Output:**
```
Top 5 rows of the dataset:
   MedInc  HouseAge  AveRooms  AveBedrms  Population  AveOccup  Latitude  Longitude  MedHouseVal
0  8.3252      41.0  6.984127   1.023810       322.0  2.555556     37.88    -122.23        4.526
1  8.3014      21.0  6.238137   0.971880      2401.0  2.109842     37.86    -122.22        3.585
2  7.2574      52.0  8.288136   1.073446       496.0  2.802260     37.85    -122.24        3.521
3  5.6431      52.0  5.817352   1.073059       558.0  2.547945     37.85    -122.25        3.413
4  3.8462      52.0  6.281853   1.081081       565.0  2.181467     37.85    -122.25        3.422

Dataset shape (rows, columns): (20640, 9)

Column names:
['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'Population', 'AveOccup', 'Latitude', 'Longitude', 'MedHouseVal']
```

#### 4. `state_hypothesis()`

**Purpose:** State a hypothesis about the data before analysis.

**Steps:**
- Print a null hypothesis (H₀)
- Print an alternative hypothesis (H₁)

**Example Output:**
```
Hypothesis Test
H₀: Distance from the coast does NOT affect house value.
H₁: Houses closer to the coast (lower longitude) are MORE expensive.
```

#### 5. `sample_data(df, sample_size=0.3)`

**Purpose:** Create a random sample of the dataset for faster processing.

**Steps:**
- Sample a fraction of the data randomly
- Print the number of rows sampled
- Return the sampled DataFrame

**Example Output:**
```
Sampled 6192 rows out of 20640
```

#### 6. `train_random_forest(df)`

**Purpose:** Train a Random Forest regressor and make predictions.

**Steps:**
- Separate features (X) and target (y)
- Split the data into training and testing sets
- Create and train a RandomForestRegressor
- Make predictions on the test set
- Print a confirmation message
- Return the test set targets and predictions

**Example Output:**
```
🌲 Random Forest trained successfully.
```

#### 7. `evaluate_model(y_true, y_pred)`

**Purpose:** Evaluate the model using regression metrics.

**Steps:**
- Calculate Mean Absolute Error (MAE)
- Calculate Mean Squared Error (MSE)
- Print the evaluation metrics

**Example Output:**
```
Model Evaluation Metrics:
🔹 Mean Absolute Error (MAE): 0.4921
🔹 Mean Squared Error (MSE): 0.5632
```

#### 8. `aggregate_predictions(predictions_list)`

**Purpose:** Aggregate predictions from multiple models.

**Steps:**
- Calculate the average of predictions from multiple models
- Print a confirmation message
- Return the aggregated predictions

**Example Output:**
```
Aggregated (average) predictions from multiple models.
```

#### 9. `run_model_pipeline()`

**Purpose:** Run the complete model pipeline.

**Steps:**
- Load and prepare the data
- Sample the data
- Train two Random Forest models
- Aggregate their predictions
- Evaluate the aggregated predictions

#### 10. `run_all()`

**Purpose:** Run all functions in sequence.

**Steps:**
- Load and prepare the data
- Save the data to CSV
- Show basic overview
- State hypothesis
- Run the model pipeline

## Testing Your Implementation

Your implementation will be tested using the provided test cases in the `test` directory. To pass all tests, make sure your functions:

1. Return the expected outputs
2. Print the required information
3. Follow the specified steps

### Running the Tests

To run the tests, use the following command:

```
python -m unittest test.test_functional
```

## Submission Guidelines

1. Complete all the required functions in `DecisionTree.py` and `Randomforest.py`
2. Ensure all tests pass
3. Submit your code files

## Evaluation Criteria

Your implementation will be evaluated based on:

1. **Correctness**: Do your functions produce the expected outputs?
2. **Completeness**: Have you implemented all required functions?
3. **Code Quality**: Is your code well-organized, commented, and efficient?
4. **Test Results**: Do all the test cases pass?

Good luck!

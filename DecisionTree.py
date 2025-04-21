import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
import joblib

# Function 1: Load and prepare the data
def load_and_prepare_data(path="iris.csv"):
    df = pd.read_csv(path)
    if 'species' in df.columns:
        df['species'] = LabelEncoder().fit_transform(df['species'])
    print(" Iris dataset loaded and prepared.")
    return df

# Function 2: Explore the data
def explore_data(df):
    print("\n Class Distribution:")
    print(df['species'].value_counts())

    print("\n Feature Stats:")
    for col in df.columns[:-1]:  # Skip 'species'
        print(f"{col.capitalize()} - Min: {df[col].min()}, Max: {df[col].max()}, Mean: {df[col].mean():.2f}")

# Function 3: Train and save the decision tree model
def train_decision_tree(X_train, y_train, path="iris_tree_model.pkl"):
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)
    joblib.dump(model, path)
    print(f"\n Model trained and saved to '{path}'")
    return model

# Function 4: Evaluate model - print prediction samples
def evaluate_model(model, X_test):
    predictions = model.predict(X_test)
    print("\n Sample Predictions:", predictions[:10])

# Function 5: Show tree depth and number of leaves
def show_tree_depth_and_leaves(model):
    print(f"\n Decision Tree Depth: {model.get_depth()}")
    print(f" Number of Leaves: {model.get_n_leaves()}")

# ---- MAIN ----
if __name__ == "__main__":
    df = load_and_prepare_data("iris.csv")

    explore_data(df)

    features = df.columns[:-1]  # All but species
    target = 'species'

    X = df[features]
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = train_decision_tree(X_train, y_train)
    evaluate_model(model, X_test)
    show_tree_depth_and_leaves(model)

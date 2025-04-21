import unittest
from test.TestUtils import TestUtils
import pandas as pd
import numpy as np
import io
import sys
import os
import joblib
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

import DecisionTree
import Randomforest


class TestDecisionTree(unittest.TestCase):
    def setUp(self):
        # Initialize TestUtils object for yaksha assertions
        self.test_obj = TestUtils()
        
        # Load the iris dataset for testing
        self.df = DecisionTree.load_and_prepare_data()
        
        # Prepare training and testing data
        self.features = self.df.columns[:-1] if self.df is not None else []
        self.target = 'species'
        self.X = self.df[self.features] if self.df is not None else pd.DataFrame()
        self.y = self.df[self.target] if self.df is not None else pd.Series()
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42) if len(self.X) > 0 else (pd.DataFrame(), pd.DataFrame(), pd.Series(), pd.Series())
        
        # Train the model
        self.model = DecisionTree.train_decision_tree(self.X_train, self.y_train)

    def test_load_and_prepare_data(self):
        """
        Test case for load_and_prepare_data() function.
        """
        try:
            df = DecisionTree.load_and_prepare_data()
            
            # Check if data is loaded correctly
            expected_columns = ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)', 'species']
            expected_rows = 150  # Iris dataset has 150 samples
            
            if (df is not None and len(df) == expected_rows and 
                all(col in df.columns for col in expected_columns)):
                self.test_obj.yakshaAssert("TestLoadAndPrepareData", True, "functional")
                print("TestLoadAndPrepareData = Passed")
            else:
                self.test_obj.yakshaAssert("TestLoadAndPrepareData", False, "functional")
                print("TestLoadAndPrepareData = Failed")
        except Exception as e:
            self.test_obj.yakshaAssert("TestLoadAndPrepareData", False, "functional")
            print(f"TestLoadAndPrepareData = Failed | Exception: {e}")

    def test_explore_data(self):
        """
        Test case for explore_data() function.
        """
        try:
            # Redirect stdout to capture print output
            captured_output = io.StringIO()
            sys.stdout = captured_output
            
            if self.df is not None:
                DecisionTree.explore_data(self.df)
            
            # Reset stdout
            sys.stdout = sys.__stdout__
            
            output = captured_output.getvalue()
            
            # Check if the output contains expected information
            if ("Class Distribution" in output and 
                "Feature Stats" in output):
                self.test_obj.yakshaAssert("TestExploreData", True, "functional")
                print("TestExploreData = Passed")
            else:
                self.test_obj.yakshaAssert("TestExploreData", False, "functional")
                print("TestExploreData = Failed")
        except Exception as e:
            self.test_obj.yakshaAssert("TestExploreData", False, "functional")
            print(f"TestExploreData = Failed | Exception: {e}")

    def test_train_decision_tree(self):
        """
        Test case for train_decision_tree() function.
        """
        try:
            # Train model with a temporary file path
            temp_model_path = "temp_test_model.pkl"
            model = DecisionTree.train_decision_tree(self.X_train, self.y_train, path=temp_model_path)
            
            # Check if model is trained and saved correctly
            if (isinstance(model, DecisionTreeClassifier) and 
                os.path.exists(temp_model_path)):
                self.test_obj.yakshaAssert("TestTrainDecisionTree", True, "functional")
                print("TestTrainDecisionTree = Passed")
            else:
                self.test_obj.yakshaAssert("TestTrainDecisionTree", False, "functional")
                print("TestTrainDecisionTree = Failed")
                
            # Clean up the temporary file
            if os.path.exists(temp_model_path):
                os.remove(temp_model_path)
        except Exception as e:
            self.test_obj.yakshaAssert("TestTrainDecisionTree", False, "functional")
            print(f"TestTrainDecisionTree = Failed | Exception: {e}")

    def test_evaluate_model(self):
        """
        Test case for evaluate_model() function.
        """
        try:
            # Redirect stdout to capture print output
            captured_output = io.StringIO()
            sys.stdout = captured_output
            
            if self.model is not None:
                DecisionTree.evaluate_model(self.model, self.X_test)
            
            # Reset stdout
            sys.stdout = sys.__stdout__
            
            output = captured_output.getvalue()
            
            # Check if the output contains expected information
            if "Sample Predictions" in output:
                self.test_obj.yakshaAssert("TestEvaluateModel", True, "functional")
                print("TestEvaluateModel = Passed")
            else:
                self.test_obj.yakshaAssert("TestEvaluateModel", False, "functional")
                print("TestEvaluateModel = Failed")
        except Exception as e:
            self.test_obj.yakshaAssert("TestEvaluateModel", False, "functional")
            print(f"TestEvaluateModel = Failed | Exception: {e}")

    def test_show_tree_depth_and_leaves(self):
        """
        Test case for show_tree_depth_and_leaves() function.
        """
        try:
            # Redirect stdout to capture print output
            captured_output = io.StringIO()
            sys.stdout = captured_output
            
            if self.model is not None:
                DecisionTree.show_tree_depth_and_leaves(self.model)
            
            # Reset stdout
            sys.stdout = sys.__stdout__
            
            output = captured_output.getvalue()
            
            # Check if the output contains expected information
            if ("Decision Tree Depth" in output and 
                "Number of Leaves" in output):
                self.test_obj.yakshaAssert("TestShowTreeDepthAndLeaves", True, "functional")
                print("TestShowTreeDepthAndLeaves = Passed")
            else:
                self.test_obj.yakshaAssert("TestShowTreeDepthAndLeaves", False, "functional")
                print("TestShowTreeDepthAndLeaves = Failed")
        except Exception as e:
            self.test_obj.yakshaAssert("TestShowTreeDepthAndLeaves", False, "functional")
            print(f"TestShowTreeDepthAndLeaves = Failed | Exception: {e}")


class TestRandomForest(unittest.TestCase):
    def setUp(self):
        # Initialize TestUtils object for yaksha assertions
        self.test_obj = TestUtils()
        
        # Load the California housing dataset for testing
        self.df = Randomforest.load_and_prepare_data()
        
        # Sample the data for faster testing
        self.sampled_df = Randomforest.sample_data(self.df, sample_size=0.1) if self.df is not None else None
        
        # Prepare training and testing data
        if self.sampled_df is not None:
            self.X = self.sampled_df.drop(columns=["MedHouseVal"]) if "MedHouseVal" in self.sampled_df.columns else pd.DataFrame()
            self.y = self.sampled_df["MedHouseVal"] if "MedHouseVal" in self.sampled_df.columns else pd.Series()
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                self.X, self.y, test_size=0.2, random_state=42) if len(self.X) > 0 else (pd.DataFrame(), pd.DataFrame(), pd.Series(), pd.Series())
        else:
            self.X = pd.DataFrame()
            self.y = pd.Series()
            self.X_train, self.X_test, self.y_train, self.y_test = pd.DataFrame(), pd.DataFrame(), pd.Series(), pd.Series()
        
        # Train a model for testing
        self.model = RandomForestRegressor(n_estimators=10, random_state=42)
        if len(self.X_train) > 0 and len(self.y_train) > 0:
            self.model.fit(self.X_train, self.y_train)
            self.predictions = self.model.predict(self.X_test)
        else:
            self.predictions = np.array([])

    def test_load_and_prepare_data(self):
        """
        Test case for load_and_prepare_data() function.
        """
        try:
            df = Randomforest.load_and_prepare_data()
            
            # Check if data is loaded correctly
            expected_columns = ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 
                               'Population', 'AveOccup', 'Latitude', 'Longitude', 'MedHouseVal']
            
            if (df is not None and len(df) > 0 and 
                all(col in df.columns for col in expected_columns)):
                self.test_obj.yakshaAssert("TestLoadAndPrepareDataRF", True, "functional")
                print("TestLoadAndPrepareDataRF = Passed")
            else:
                self.test_obj.yakshaAssert("TestLoadAndPrepareDataRF", False, "functional")
                print("TestLoadAndPrepareDataRF = Failed")
        except Exception as e:
            self.test_obj.yakshaAssert("TestLoadAndPrepareDataRF", False, "functional")
            print(f"TestLoadAndPrepareDataRF = Failed | Exception: {e}")

    def test_save_data_to_csv(self):
        """
        Test case for save_data_to_csv() function.
        """
        try:
            # Use a temporary file path for testing
            temp_csv_path = "temp_test_housing.csv"
            
            # Redirect stdout to capture print output
            captured_output = io.StringIO()
            sys.stdout = captured_output
            
            if self.df is not None:
                Randomforest.save_data_to_csv(self.df, filename=temp_csv_path)
            
            # Reset stdout
            sys.stdout = sys.__stdout__
            
            # Check if file was created and contains data
            if os.path.exists(temp_csv_path):
                saved_df = pd.read_csv(temp_csv_path)
                if len(saved_df) == len(self.df):
                    self.test_obj.yakshaAssert("TestSaveDataToCsv", True, "functional")
                    print("TestSaveDataToCsv = Passed")
                else:
                    self.test_obj.yakshaAssert("TestSaveDataToCsv", False, "functional")
                    print("TestSaveDataToCsv = Failed")
                
                # Clean up the temporary file
                os.remove(temp_csv_path)
            else:
                self.test_obj.yakshaAssert("TestSaveDataToCsv", False, "functional")
                print("TestSaveDataToCsv = Failed")
        except Exception as e:
            self.test_obj.yakshaAssert("TestSaveDataToCsv", False, "functional")
            print(f"TestSaveDataToCsv = Failed | Exception: {e}")

    def test_basic_overview(self):
        """
        Test case for basic_overview() function.
        """
        try:
            # Redirect stdout to capture print output
            captured_output = io.StringIO()
            sys.stdout = captured_output
            
            if self.df is not None:
                Randomforest.basic_overview(self.df)
            
            # Reset stdout
            sys.stdout = sys.__stdout__
            
            output = captured_output.getvalue()
            
            # Check if the output contains expected information
            if ("Top 5 rows" in output and 
                "Dataset shape" in output and
                "Column names" in output):
                self.test_obj.yakshaAssert("TestBasicOverview", True, "functional")
                print("TestBasicOverview = Passed")
            else:
                self.test_obj.yakshaAssert("TestBasicOverview", False, "functional")
                print("TestBasicOverview = Failed")
        except Exception as e:
            self.test_obj.yakshaAssert("TestBasicOverview", False, "functional")
            print(f"TestBasicOverview = Failed | Exception: {e}")

    def test_train_random_forest(self):
        """
        Test case for train_random_forest() function.
        """
        try:
            # Redirect stdout to capture print output
            captured_output = io.StringIO()
            sys.stdout = captured_output
            
            if self.sampled_df is not None:
                y_test, predictions = Randomforest.train_random_forest(self.sampled_df)
            else:
                y_test, predictions = None, None
            
            # Reset stdout
            sys.stdout = sys.__stdout__
            
            # Check if training worked correctly
            if (y_test is not None and predictions is not None and
                len(y_test) > 0 and 
                len(predictions) == len(y_test)):
                self.test_obj.yakshaAssert("TestTrainRandomForest", True, "functional")
                print("TestTrainRandomForest = Passed")
            else:
                self.test_obj.yakshaAssert("TestTrainRandomForest", False, "functional")
                print("TestTrainRandomForest = Failed")
        except Exception as e:
            self.test_obj.yakshaAssert("TestTrainRandomForest", False, "functional")
            print(f"TestTrainRandomForest = Failed | Exception: {e}")

    def test_state_hypothesis(self):
        """
        Test case for state_hypothesis() function.
        """
        try:
            # Redirect stdout to capture print output
            captured_output = io.StringIO()
            sys.stdout = captured_output
            
            Randomforest.state_hypothesis()
            
            # Reset stdout
            sys.stdout = sys.__stdout__
            
            output = captured_output.getvalue()
            
            # Check if the output contains expected information
            if ("Hypothesis Test" in output and 
                "H₀" in output and
                "H₁" in output):
                self.test_obj.yakshaAssert("TestStateHypothesis", True, "functional")
                print("TestStateHypothesis = Passed")
            else:
                self.test_obj.yakshaAssert("TestStateHypothesis", False, "functional")
                print("TestStateHypothesis = Failed")
        except Exception as e:
            self.test_obj.yakshaAssert("TestStateHypothesis", False, "functional")
            print(f"TestStateHypothesis = Failed | Exception: {e}")


if __name__ == '__main__':
    unittest.main()

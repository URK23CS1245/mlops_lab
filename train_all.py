"""
Train all models at once
Run this script to train Linear Regression, Decision Tree, and Random Forest models
"""

import linear_regression
import decision_tree
import random_forest

if __name__ == "__main__":
    print("=" * 60)
    print("Training All Models")
    print("=" * 60)
    
    print("\n1/3 Training Linear Regression...")
    linear_regression.train_model()
    
    print("\n2/3 Training Decision Tree...")
    decision_tree.train_model()
    
    print("\n3/3 Training Random Forest...")
    random_forest.train_model()
    
    print("\n" + "=" * 60)
    print("All models trained successfully!")
    print("=" * 60)

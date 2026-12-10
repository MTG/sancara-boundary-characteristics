

### GB


data = df[df['type']=='start']
del data['type']
del data['track']
del data['raga']



import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score
import xgboost as xgb

def train_xgboost(df, target_col="real", test_size=0.3, random_state=42):
    # Separate features and target
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Optional: handle categorical features here if needed
    # For example, encode 'is_stable' if it's categorical, or convert dtypes

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Define XGBoost classifier
    model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=random_state)

    # Hyperparameter grid for tuning
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.1, 0.2],
        'subsample': [0.7, 1.0],
        'colsample_bytree': [0.7, 1.0]
    }

    # Set up GridSearchCV with 5-fold cross-validation
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        scoring='accuracy',
        cv=5,
        verbose=1,
        n_jobs=1
    )

    # Fit GridSearchCV
    grid_search.fit(X_train, y_train)

    print(f"Best params: {grid_search.best_params_}")
    print(f"Best CV accuracy: {grid_search.best_score_:.4f}")

    # Evaluate on test set
    best_model = grid_search.best_estimator_
    y_pred = best_model.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)
    print(f"Test accuracy: {test_acc:.4f}")

    return best_model, grid_search, (X_test, y_test, y_pred)










train_xgboost(data)
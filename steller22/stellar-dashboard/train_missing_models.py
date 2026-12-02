"""
Train the 3 missing ML models (Decision Tree, Logistic Regression, Naive Bayes)
using the same pipeline and hyperparameters from the Stellar_All.ipynb notebook.
Saves them to saved_models/ alongside the existing RF, MLP, and SOM models.
"""
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "star_classification.csv")
SAVE = os.path.join(HERE, "saved_models")

# ---- Load & clean data (same as notebook) ----
df = pd.read_csv(DATA)

columns_to_drop = ['obj_ID', 'spec_obj_ID', 'run_ID', 'rerun_ID', 'field_ID', 'fiber_ID', 'plate', 'cam_col']
df_clean = df.drop(columns=columns_to_drop)
df_clean.rename(columns={'u': 'ultraviolet', 'g': 'green', 'r': 'red', 'i': 'infrared_1', 'z': 'infrared_2'}, inplace=True)

cols_fix = ['ultraviolet', 'green', 'infrared_2']
for col in cols_fix:
    df_clean.loc[df_clean[col] == -9999, col] = np.nan
    df_clean[col] = df_clean[col].fillna(df_clean[col].median())

feature_cols = ['alpha', 'delta', 'ultraviolet', 'green', 'red', 'infrared_1', 'infrared_2', 'redshift']
X = df_clean[feature_cols].copy()
y = df_clean['class'].copy()

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

# ---- Define the 3 missing models (same as notebook) ----
models = {
    'Logistic Regression': Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(max_iter=3000, class_weight='balanced', random_state=42))
    ]),
    'Naive Bayes': Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('classifier', GaussianNB())
    ]),
    'Decision Tree': Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('classifier', DecisionTreeClassifier(class_weight='balanced', random_state=42))
    ]),
}

param_grids = {
    'Logistic Regression': {
        'classifier__C': [0.01, 0.1, 1, 10, 100]
    },
    'Naive Bayes': {
        'classifier__var_smoothing': np.logspace(-12, -7, 6)
    },
    'Decision Tree': {
        'classifier__criterion': ['gini', 'entropy'],
        'classifier__max_depth': [None, 10, 20, 30],
        'classifier__min_samples_split': [2, 5, 10],
        'classifier__min_samples_leaf': [1, 2, 4]
    }
}

# ---- Train with RandomizedSearchCV (same as notebook) ----
os.makedirs(SAVE, exist_ok=True)

for name, model in models.items():
    print(f"\nTuning {name}...")
    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_grids[name],
        n_iter=8,
        scoring='f1_macro',
        cv=cv,
        random_state=42,
        n_jobs=1,
        refit=True,
        verbose=1
    )
    search.fit(X_train, y_train)
    best = search.best_estimator_

    # Save the model
    fname = name.lower().replace(' ', '_') + '.pkl'
    path = os.path.join(SAVE, fname)
    joblib.dump(best, path)
    print(f"  Best CV F1-Macro: {search.best_score_:.4f}")
    print(f"  Best Parameters: {search.best_params_}")
    print(f"  Saved to: {path}")

print("\n✅ All 3 missing models trained and saved!")

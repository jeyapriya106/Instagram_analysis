# =========================================================
# FILE NAME : train_model.py
# =========================================================

import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

from xgboost import XGBRegressor

print("=" * 60)
print("🚀 INSTAVISION FINAL MODEL TRAINING")
print("=" * 60)

# =========================================================
# LOAD DATASET
# =========================================================

df = pd.read_csv("Instagram_Analytics.csv")

print("\nDataset Loaded :", df.shape)

# =========================================================
# REMOVE EXTRA COLUMN
# =========================================================

if 'post_id' in df.columns:
    df.drop(columns=['post_id'], inplace=True)

# =========================================================
# CLEAN DATA
# =========================================================

df.drop_duplicates(inplace=True)

df.dropna(inplace=True)

# =========================================================
# REMOVE NEGATIVE VALUES
# =========================================================

numeric_cols = df.select_dtypes(
    include=['int64', 'float64']
).columns

for col in numeric_cols:

    df = df[df[col] >= 0]

# =========================================================
# CREATE TARGET EXACTLY LIKE DATASET
# =========================================================

df['engagement_rate'] = (

    (
        df['likes'] +

        df['comments'] +

        df['shares'] +

        df['saves']
    )

    / df['impressions']

) * 100

# =========================================================
# CLIP VALUES
# =========================================================

df['engagement_rate'] = df[
    'engagement_rate'
].clip(0, 100)

print("\nDataset After Cleaning :", df.shape)

# =========================================================
# FEATURES
# =========================================================

X = df.drop('engagement_rate', axis=1)

y = df['engagement_rate']

# =========================================================
# COLUMN TYPES
# =========================================================

num_cols = X.select_dtypes(
    include=['int64', 'float64']
).columns

cat_cols = X.select_dtypes(
    include=['object', 'string']
).columns

# =========================================================
# PREPROCESSING
# =========================================================

numeric_transformer = Pipeline(steps=[

    (
        'imputer',
        SimpleImputer(strategy='median')
    ),

    (
        'scaler',
        StandardScaler()
    )
])

categorical_transformer = Pipeline(steps=[

    (
        'imputer',
        SimpleImputer(strategy='most_frequent')
    ),

    (
        'onehot',
        OneHotEncoder(handle_unknown='ignore')
    )
])

preprocessor = ColumnTransformer(
    transformers=[

        (
            'num',
            numeric_transformer,
            num_cols
        ),

        (
            'cat',
            categorical_transformer,
            cat_cols
        )
    ]
)

# =========================================================
# BEST MODEL
# =========================================================

model = XGBRegressor(

    n_estimators=2000,

    learning_rate=0.01,

    max_depth=12,

    min_child_weight=1,

    subsample=1.0,

    colsample_bytree=1.0,

    gamma=0,

    reg_alpha=0,

    reg_lambda=1,

    objective='reg:squarederror',

    random_state=42
)

# =========================================================
# PIPELINE
# =========================================================

pipeline = Pipeline(steps=[

    (
        'preprocessor',
        preprocessor
    ),

    (
        'model',
        model
    )
])

# =========================================================
# TRAIN TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.1,

    random_state=42
)

# =========================================================
# TRAIN MODEL
# =========================================================

print("\nTraining Model...\n")

pipeline.fit(X_train, y_train)

# =========================================================
# PREDICT
# =========================================================

preds = pipeline.predict(X_test)

# =========================================================
# METRICS
# =========================================================

r2 = r2_score(y_test, preds)

mae = mean_absolute_error(y_test, preds)

rmse = np.sqrt(
    mean_squared_error(y_test, preds)
)

print(f"✅ R² Score  : {r2:.6f}")

print(f"✅ MAE Score : {mae:.6f}")

print(f"✅ RMSE      : {rmse:.6f}")

# =========================================================
# COMPARE VALUES
# =========================================================

comparison = pd.DataFrame({

    'Actual': y_test.values[:20],

    'Predicted': preds[:20]
})

print("\n")
print(comparison)

# =========================================================
# SAVE MODEL
# =========================================================

with open(
    "instavision_model.pkl",
    "wb"
) as f:

    pickle.dump(pipeline, f)

print("\n💾 Model Saved Successfully")

print("=" * 60)
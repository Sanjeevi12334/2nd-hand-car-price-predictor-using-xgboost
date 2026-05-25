import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from category_encoders import CountEncoder
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import IsolationForest
from xgboost import XGBRegressor
from imblearn.pipeline import Pipeline

# Load dataset
df = pd.read_csv('cardekho_dataset.csv')

if 'Unnamed: 0' in df.columns:
    df = df.drop(columns=['Unnamed: 0'])

df = df.drop(columns=['car_name'])

X = df.drop(columns=['selling_price'])
y = np.log1p(df['selling_price'])

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ('count', CountEncoder(handle_unknown=0), ['brand', 'model']),
        ('ord',
         OrdinalEncoder(
             handle_unknown='use_encoded_value',
             unknown_value=-1
         ),
         ['seller_type', 'fuel_type', 'transmission_type'])
    ],
    remainder='passthrough'
)

# Transform data
X_train_transformed = preprocessor.fit_transform(X_train)

# Remove outliers
iso = IsolationForest(
    contamination=0.05,
    random_state=42
)

mask = iso.fit_predict(X_train_transformed) == 1

X_train_clean = X_train.iloc[mask]
y_train_clean = y_train.iloc[mask]

# Final pipeline
ml_model = Pipeline([
    ('preprocessing', preprocessor),
    ('model', 
     XGBRegressor(
         n_estimators=200,
         learning_rate=0.05,
         subsample=0.8,
         colsample_bytree=0.8,
         max_depth=10,
         random_state=42
     ))
])

# Train
ml_model.fit(X_train_clean, y_train_clean)

# Save model
joblib.dump(ml_model, 'model.pkl')

print("Model saved successfully!")
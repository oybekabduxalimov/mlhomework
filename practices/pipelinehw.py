import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import FunctionTransformer
from sklearn.metrics import accuracy_score

# Golf dataset
dataset_dict = {
    'Outlook': ['sunny', 'sunny', 'overcast', 'rainy', 'rainy', 'rainy', 'overcast', 
                'sunny', 'sunny', 'rainy', 'sunny', 'overcast', 'overcast', 'rainy'],
    'Temperature': [85.0, 80.0, 83.0, 70.0, 68.0, 65.0, 64.0, 72.0, 69.0, 75.0, 75.0, 72.0, 81.0, 71.0],
    'Humidity': [85.0, 90.0, 78.0, 96.0, 80.0, 70.0, 65.0, 95.0, 70.0, 80.0, 70.0, 90.0, 75.0, 80.0],
    'Wind': [False, True, False, False, False, True, True, False, False, False, True, True, False, True],
    'Play': ['No', 'No', 'Yes', 'Yes', 'Yes', 'No', 'Yes', 'No', 'Yes', 'Yes', 'Yes', 'Yes', 'Yes', 'No']
}
df = pd.DataFrame(dataset_dict)
df['Play'] = (df['Play'] == 'Yes').astype(int)

# Define features and target
X, y = df.drop('Play', axis=1), df['Play']
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.5, shuffle=False, random_state=42)

# Custom transformer for log-transforming Humidity
log_transformer = FunctionTransformer(np.log1p, validate=False)

# ColumnTransformer for basic preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ('num_temp', StandardScaler(), ['Temperature']),  # Scale Temperature
        ('num_hum', Pipeline([  # Chain log-transform and scaling for Humidity
            ('log', log_transformer),
            ('scale', StandardScaler())
        ]), ['Humidity']),
        ('cat', OneHotEncoder(drop='first'), ['Outlook', 'Wind'])  # Encode categorical columns
    ])

# FeatureUnion to combine original features with polynomial features
feature_combiner = FeatureUnion([
    ('original', preprocessor),  # Original preprocessed features
    ('poly', Pipeline([  # Polynomial features for numerical columns
        ('select_num', ColumnTransformer([('num', 'passthrough', ['Temperature', 'Humidity'])])),
        ('poly', PolynomialFeatures(degree=2, include_bias=False))
    ]))
])

# Full Pipeline
pipeline = Pipeline(steps=[
    ('features', feature_combiner),  # Combine features
    ('classifier', LogisticRegression(random_state=42))  # Model
])

# Fit and evaluate
pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_test)
print(f"Test Accuracy: {accuracy_score(y_test, y_pred):.3f}")

# Get feature names and coefficients
cat_features = pipeline.named_steps['features'].transformer_list[0][1].named_transformers_['cat'].get_feature_names_out(['Outlook', 'Wind']).tolist()
num_features = ['Temperature', 'Humidity']
poly_features = pipeline.named_steps['features'].transformer_list[1][1].named_steps['poly'].get_feature_names_out(['Temperature', 'Humidity']).tolist()
all_features = cat_features + num_features + poly_features
coefs = pipeline.named_steps['classifier'].coef_[0]
feature_importance = pd.DataFrame({'Feature': all_features, 'Coefficient': coefs})
print("\nFeature Coefficients:")
print(feature_importance.sort_values('Coefficient', ascending=False))

import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, root_mean_squared_error, mean_squared_error

df = pd.read_csv('insurance.csv')
# print(df)

X = df.drop('charges', axis=1)
y = df['charges']

num_feature = X.select_dtypes(include=['int64', 'float64']).columns
cat_feature = X.select_dtypes(include=['object']).columns


num_transformer = Pipeline(
    steps = [
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', RobustScaler())
    ]
)


cat_transformer = Pipeline(
    steps = [
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore'))
    ]
)


preprocessor = ColumnTransformer(
    transformers= [
        ('num', num_transformer, num_feature),
        ('cat', cat_transformer, cat_feature)
    ]
)

gb_model = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    min_samples_split=5,
    subsample=0.8,
    random_state=42
)

gb_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', gb_model)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

gb_pipeline.fit(X_train, y_train)

y_pred = gb_pipeline.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"RMSE: {rmse:.4f}")
print(f"R2 Score: {r2:.4f}")


with open("insurance_gb_pipeline.pkl", "wb") as f:
    pickle.dump(gb_pipeline, f)

print("✅ Gradient Boosting pipeline saved as insurance_gb_pipeline.pkl")

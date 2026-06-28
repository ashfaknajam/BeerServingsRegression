import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib

# Load dataset
df = pd.read_csv("beer-servings.csv")

# Drop rows with missing feature or target values
df = df.dropna(subset=['beer_servings', 'total_litres_of_pure_alcohol'])
print(f"Rows after dropping missing values: {len(df)}")
print(df[['beer_servings', 'total_litres_of_pure_alcohol']].head())

# Feature
X = df[['beer_servings']]

# Target
y = df['total_litres_of_pure_alcohol']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train the model
model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

# Save the model
joblib.dump(model, "model.pkl")

print("Model trained successfully!")
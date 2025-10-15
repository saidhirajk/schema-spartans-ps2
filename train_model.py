import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import pickle

# Load data
df = pd.read_csv("mock_material_data.csv")

# Encode categorical variables
for col in ['Region', 'Project_Type', 'Material_Type']:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

# Features & Target
X = df[['Region', 'Project_Type', 'Material_Type', 'Budget', 'Historical_Demand', 'Season']]
y = df['Predicted_Demand']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
print(f"✅ Model trained successfully | MAE: {round(mae, 2)}")

# Save trained model
pickle.dump(model, open("rf_model.pkl", "wb"))
print("✅ Model saved as 'rf_model.pkl'")

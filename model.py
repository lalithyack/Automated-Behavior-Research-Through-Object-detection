import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import xgboost as xgb
import os

# Create models directory if it doesn't exist
os.makedirs('models', exist_ok=True)

# Load the final dataset CSV file
df = pd.read_csv('data/dataset.csv')

# Prepare feature matrix X and target vector y
X = df.drop(['label', 'image_name'], axis=1)
y = df['label'].map({'Suspicious': 0, 'Normal': 1})

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Create and configure the XGBoost classifier
model = xgb.XGBClassifier(
    n_estimators=50,
    eval_metric='logloss',
    objective='binary:logistic',
    tree_method='hist',
    eta=0.1,
    max_depth=3,
    enable_categorical=True
)

# Train the model
model.fit(X_train, y_train)

# Output the model details
print(model)

# Make predictions on the test set
y_pred = model.predict(X_test)

# Evaluate the model's accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2f}")

# Save the trained model to the models folder
model.save_model("models/trained_model.json")
print("Model training complete. Saved to models/trained_model.json")
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import joblib # Used for saving the model

print("--- Hand Gesture Recognition Model Training ---")

# =============================================
# STEP 1: LOAD AND PREPARE THE DATA
# =============================================
print("\n[STEP 1] Loading and preparing data...")

# Load the dataset from the CSV file
try:
    df = pd.read_csv('hand_gesture_dataset.csv')
    print(f"Dataset loaded successfully with {df.shape[0]} samples.")
except FileNotFoundError:
    print("\n[ERROR] 'hand_gesture_dataset.csv' not found.")
    print("Please make sure you have collected data using the data_collection.py script.")
    exit()

# --- Feature and Label Separation ---
# X contains all the feature columns (landmarks and angles)
# y contains the target labels (the gesture names)
X = df.drop('label', axis=1)
y = df['label']

# --- Handling Categorical Data ---
# 'handedness' is a categorical feature (Left/Right). We convert it to numbers
# using one-hot encoding so the model can process it.
X = pd.get_dummies(X, columns=['handedness'], drop_first=True)

# The labels (e.g., 'fist', 'open') are also text. We need to convert them to
# numerical format (e.g., 0, 1). LabelEncoder does this.
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print("Data preparation complete.")
print(f"Number of features: {X.shape[1]}")
print(f"Number of classes: {len(np.unique(y_encoded))}")
print(f"Classes: {label_encoder.classes_}")

# =============================================
# STEP 2: SPLIT THE DATA
# =============================================
print("\n[STEP 2] Splitting data into training and testing sets...")

# We split the dataset into two parts: a training set and a testing set.
# The model learns from the training set.
# The testing set is used to evaluate how well the model performs on unseen data.
# test_size=0.2 means 20% of the data will be used for testing.
# random_state ensures that the split is the same every time you run the script.
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)
print("Data split complete.")
print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")


# =============================================
# STEP 3: TRAIN THE XGBOOST MODEL
# =============================================
print("\n[STEP 3] Training the XGBoost model...")

# Initialize the XGBoost Classifier.
# objective='multi:softmax' is used for multi-class classification.
# num_class is the number of different gestures we have.
model = xgb.XGBClassifier(
    objective='multi:softmax',
    num_class=len(label_encoder.classes_),
    eval_metric='mlogloss',
    use_label_encoder=False # Suppress a deprecation warning
)

# Train the model on the training data.
model.fit(X_train, y_train)

print("Model training complete.")


# =============================================
# STEP 4: EVALUATE THE MODEL
# =============================================
print("\n[STEP 4] Evaluating the model...")

# Make predictions on the test data (the data the model has never seen).
y_pred = model.predict(X_test)

# --- Accuracy ---
# Calculate the accuracy: (number of correct predictions) / (total number of predictions)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

# --- Classification Report ---
# This report shows precision, recall, and F1-score for each class.
# - Precision: Of all the times the model predicted a class, how often was it right?
# - Recall: Of all the actual instances of a class, how many did the model correctly identify?
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

# --- Confusion Matrix ---
# A confusion matrix shows a more detailed breakdown of correct and incorrect predictions.
# The diagonal shows correct predictions. Off-diagonal elements are errors.
print("\nGenerating Confusion Matrix...")
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
plt.title('Confusion Matrix')
plt.ylabel('Actual Label')
plt.xlabel('Predicted Label')
plt.show()


# =============================================
# STEP 5: SAVE THE MODEL AND ENCODER
# =============================================
print("\n[STEP 5] Saving the model and label encoder...")

# We save the trained model so we can use it later in our real-time application
# without having to retrain it every time.
joblib.dump(model, 'xgboost_model.joblib')

# We also need to save the label encoder, so we can convert the model's
# numerical predictions back into their original text labels (e.g., 0 -> 'fist').
joblib.dump(label_encoder, 'label_encoder.joblib')

print("\nModel and encoder saved successfully as 'xgboost_model.joblib' and 'label_encoder.joblib'.")
print("--- Training script finished. ---")

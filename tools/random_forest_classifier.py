import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# --- Step 1: Load Data ---
data = pd.read_csv('your_labeled_data.csv') # Replace with your file

# --- Step 2: Feature Engineering (TF-IDF) ---
tfidf_vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
tfidf_matrix = tfidf_vectorizer.fit_transform(data['description'])

# --- Step 3: Split Data ---
X = tfidf_matrix
y = data['noteworthiness']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# --- Step 4: Train Random Forest ---
rf_classifier = RandomForestClassifier(random_state=42)
rf_classifier.fit(X_train, y_train)

# --- Step 5: Make Predictions ---
y_pred = rf_classifier.predict(X_test)

# --- Step 6: Evaluate Performance ---
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy on Test Set: {accuracy:.4f}")
print("\nClassification Report on Test Set:")
print(classification_report(y_test, y_pred))

print("\nRandom Forest Classification completed!")
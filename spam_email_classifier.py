import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ==========================
# Step 1: Load Dataset
# ==========================

df = pd.read_csv(
    "spam.csv",
    encoding="latin-1"
)

# Keep only required columns
df = df[['v1', 'v2']]

# Rename columns
df.columns = ['Label', 'Message']

print("Dataset Shape:", df.shape)

print("\nFirst 5 Rows:")
print(df.head())

# ==========================
# Step 2: Convert Labels
# ==========================

df["Label"] = df["Label"].map({
    "ham": 0,
    "spam": 1
})

# ==========================
# Step 3: Features & Target
# ==========================

X = df["Message"]
y = df["Label"]

# ==========================
# Step 4: Train-Test Split
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================
# Step 5: TF-IDF Vectorization
# ==========================

vectorizer = TfidfVectorizer(
    stop_words="english"
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# ==========================
# Step 6: Train Naive Bayes Model
# ==========================

model = MultinomialNB()

model.fit(
    X_train_tfidf,
    y_train
)

# ==========================
# Step 7: Predictions
# ==========================

y_pred = model.predict(X_test_tfidf)

# ==========================
# Step 8: Accuracy
# ==========================

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\nAccuracy:", round(accuracy * 100, 2), "%")

# ==========================
# Step 9: Classification Report
# ==========================

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Ham", "Spam"]
    )
)

# ==========================
# Step 10: Confusion Matrix
# ==========================

cm = confusion_matrix(
    y_test,
    y_pred
)

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Ham", "Spam"],
    yticklabels=["Ham", "Spam"]
)

plt.title("Spam Email Classifier - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()

# ==========================
# Step 11: Test Custom Messages
# ==========================

sample_messages = [
    "Congratulations! You have won a free iPhone. Claim now.",
    "Hey, are we meeting tomorrow for the project discussion?",
    "URGENT! You have won a $1000 Walmart gift card."
]

sample_features = vectorizer.transform(
    sample_messages
)

predictions = model.predict(
    sample_features
)

print("\nCustom Message Predictions:\n")

for msg, pred in zip(sample_messages, predictions):

    if pred == 1:
        result = "Spam"
    else:
        result = "Not Spam"

    print("Message:", msg)
    print("Prediction:", result)
    print()
# train_model.py
# Fake News Detection - Model Training
# ------------------------------------
# Steps:
# 1. Load True.csv and Fake.csv
# 2. Add labels and combine
# 3. Clean text
# 4. Split into train/test
# 5. TF-IDF vectorization
# 6. Train Logistic Regression model
# 7. Evaluate performance
# 8. Save model + vectorizer

import pandas as pd
import re, html
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import pickle

# -----------------------
# Step 1: Load datasets
# -----------------------
TRUE_CSV = r"C:\Users\Chetana\OneDrive\Desktop\python_ud\TEXTANALYSIS\FakeNewsDetection\data\True.csv"
FAKE_CSV = r"C:\Users\Chetana\OneDrive\Desktop\python_ud\TEXTANALYSIS\FakeNewsDetection\data\Fake.csv"

true_df = pd.read_csv(TRUE_CSV)
fake_df = pd.read_csv(FAKE_CSV)

# -----------------------
# Step 2: Add labels and combine
# -----------------------
true_df["label"] = "REAL"
fake_df["label"] = "FAKE"

def make_content(df):
    if "title" in df.columns and "text" in df.columns:
        return df["title"].astype(str) + " " + df["text"].astype(str)
    elif "text" in df.columns:
        return df["text"].astype(str)
    elif "content" in df.columns:
        return df["content"].astype(str)
    else:
        raise RuntimeError("CSV missing expected columns (title/text/content).")

true_df["content"] = make_content(true_df)
fake_df["content"] = make_content(fake_df)

df = pd.concat([true_df[["content","label"]], fake_df[["content","label"]]], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print("Combined dataset shape:", df.shape)
print(df["label"].value_counts())
print("Sample REAL article:\n", df[df.label=="REAL"].iloc[0]["content"][:200], "\n")

# -----------------------
# Step 3: Clean text
# -----------------------
URL_RE = re.compile(r'https?://\S+|www\.\S+')
TAG_RE = re.compile(r'<.*?>')
NON_ALPHANUM = re.compile(r'[^0-9a-zA-Z\s]+')

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = URL_RE.sub(' ', text)
    text = TAG_RE.sub(' ', text)
    text = NON_ALPHANUM.sub(' ', text)
    text = text.replace("\n"," ").replace("\r"," ")
    text = re.sub(r'\s+', ' ', text).strip().lower()
    return text

df["clean"] = df["content"].apply(clean_text)
print("Cleaned example:\n", df["clean"].iloc[0][:300], "\n")

# -----------------------
# Step 4: Train/test split
# -----------------------
X = df["clean"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print("Train size:", X_train.shape[0], " Test size:", X_test.shape[0])

# -----------------------
# Step 5: TF-IDF
# -----------------------
vectorizer = TfidfVectorizer(
    stop_words="english", max_df=0.7, min_df=5, ngram_range=(1,2)
)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("TF-IDF matrix shape:", X_train_tfidf.shape, "\n")

# -----------------------
# Step 6: Train model
# -----------------------
model = LogisticRegression(
    max_iter=1000, class_weight="balanced", random_state=42
)
model.fit(X_train_tfidf, y_train)

# -----------------------
# Step 7: Evaluate
# -----------------------
y_pred = model.predict(X_test_tfidf)
acc = accuracy_score(y_test, y_pred)
print("Accuracy:", round(acc, 4))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -----------------------
# Step 8: Save model + vectorizer
# -----------------------
with open("news_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("\nModel and vectorizer saved as news_model.pkl and vectorizer.pkl")

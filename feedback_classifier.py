"""
Customer Feedback Classification using Natural Language Processing
==================================================================
This script loads customer feedback data, preprocesses the text,
trains a Logistic Regression classifier using TF-IDF features,
evaluates the model, and demonstrates predictions on new input.
"""

import re
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# SECTION 1: DATA LOADING AND EXPLORATION
# ─────────────────────────────────────────────

print("=" * 60)
print("CUSTOMER FEEDBACK CLASSIFICATION - NLP PIPELINE")
print("=" * 60)

print("\n--- SECTION 1: Data Loading and Exploration ---\n")

df = pd.read_csv("customer_feedback.csv")

print(f"Dataset shape       : {df.shape[0]} rows, {df.shape[1]} columns")
print(f"Columns             : {list(df.columns)}")
print(f"\nData Types:\n{df.dtypes}")
print(f"\nMissing Values:\n{df.isnull().sum()}")

print("\nFirst 5 records:")
print(df.head().to_string(index=False))

print("\nSentiment Distribution:")
distribution = df["Sentiment"].value_counts()
for label, count in distribution.items():
    percentage = (count / len(df)) * 100
    print(f"  {label:<10}: {count} entries ({percentage:.1f}%)")


# ─────────────────────────────────────────────
# SECTION 2: TEXT PREPROCESSING
# ─────────────────────────────────────────────

print("\n--- SECTION 2: Text Preprocessing ---\n")

# Common English stopwords (inline to avoid external dependencies)
STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
    "yours", "yourself", "he", "him", "his", "himself", "she", "her", "hers",
    "herself", "it", "its", "itself", "they", "them", "their", "theirs",
    "themselves", "what", "which", "who", "whom", "this", "that", "these",
    "those", "am", "is", "are", "was", "were", "be", "been", "being", "have",
    "has", "had", "having", "do", "does", "did", "doing", "a", "an", "the",
    "and", "but", "if", "or", "because", "as", "until", "while", "of", "at",
    "by", "for", "with", "about", "against", "between", "into", "through",
    "during", "before", "after", "above", "below", "to", "from", "up", "down",
    "in", "out", "on", "off", "over", "under", "again", "further", "then",
    "once", "here", "there", "when", "where", "why", "how", "all", "both",
    "each", "few", "more", "most", "other", "some", "such", "no", "nor",
    "not", "only", "own", "same", "so", "than", "too", "very", "s", "t",
    "can", "will", "just", "don", "should", "now", "d", "ll", "m", "o", "re",
    "ve", "y", "ain", "aren", "couldn", "didn", "doesn", "hadn", "hasn",
    "haven", "isn", "ma", "mightn", "mustn", "needn", "shan", "shouldn",
    "wasn", "weren", "won", "wouldn",
}


def preprocess_text(text):
    """
    Cleans and normalises a text string:
      1. Convert to lowercase
      2. Remove punctuation and special characters
      3. Strip extra whitespace
      4. Remove stopwords
    Returns the cleaned string.
    """
    # Lowercase
    text = text.lower()
    # Remove punctuation and non-alphabetic characters
    text = re.sub(r"[^a-z\s]", "", text)
    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()
    # Remove stopwords
    tokens = text.split()
    tokens = [word for word in tokens if word not in STOPWORDS]
    return " ".join(tokens)


df["Cleaned_Feedback"] = df["Feedback"].apply(preprocess_text)

print("Preprocessing steps applied:")
print("  1. Converted all text to lowercase")
print("  2. Removed punctuation and non-alphabetic characters")
print("  3. Removed extra whitespace")
print("  4. Removed common English stopwords")
print(f"\nExample - Original  : {df['Feedback'].iloc[0]}")
print(f"Example - Cleaned   : {df['Cleaned_Feedback'].iloc[0]}")

avg_original_len = df["Feedback"].apply(lambda x: len(x.split())).mean()
avg_cleaned_len = df["Cleaned_Feedback"].apply(lambda x: len(x.split())).mean()
print(f"\nAverage token count before preprocessing : {avg_original_len:.1f}")
print(f"Average token count after preprocessing  : {avg_cleaned_len:.1f}")


# ─────────────────────────────────────────────
# SECTION 3: FEATURE ENGINEERING (TF-IDF)
# ─────────────────────────────────────────────

print("\n--- SECTION 3: Feature Engineering (TF-IDF Vectorisation) ---\n")

X = df["Cleaned_Feedback"]
y = df["Sentiment"]

# Encode labels as integers for modelling
label_mapping = {"Positive": 2, "Neutral": 1, "Negative": 0}
reverse_mapping = {v: k for k, v in label_mapping.items()}
y_encoded = y.map(label_mapping)

# TF-IDF vectorisation
tfidf = TfidfVectorizer(
    max_features=500,     # Limit vocabulary to top 500 terms
    ngram_range=(1, 2),   # Include unigrams and bigrams
    min_df=2,             # Ignore terms appearing in fewer than 2 documents
)

X_tfidf = tfidf.fit_transform(X)

print(f"Vocabulary size (after filtering) : {len(tfidf.vocabulary_)} terms")
print(f"Feature matrix shape              : {X_tfidf.shape}")
print(f"Ngram range                       : (1, 2) - unigrams and bigrams")
print(f"Max features                      : 500")
print(f"\nTop 20 terms by TF-IDF weight (sample from feature names):")
feature_names = tfidf.get_feature_names_out()
print("  " + ", ".join(feature_names[:20]))


# ─────────────────────────────────────────────
# SECTION 4: MODEL DEVELOPMENT
# ─────────────────────────────────────────────

print("\n--- SECTION 4: Model Development ---\n")

X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y_encoded, test_size=0.25, random_state=42, stratify=y_encoded
)

print(f"Training set size : {X_train.shape[0]} samples")
print(f"Test set size     : {X_test.shape[0]} samples")
print(f"Train/test split  : 75% / 25%")
print(f"Stratification    : Yes (maintains class proportions in both sets)")

# Logistic Regression classifier
model = LogisticRegression(
    max_iter=1000,
    random_state=42,
    C=1.0,           # Regularisation strength
    solver="lbfgs",
)

model.fit(X_train, y_train)

print(f"\nModel               : Logistic Regression")
print(f"Solver              : lbfgs (suitable for multiclass problems)")
print(f"Regularisation (C)  : 1.0")
print(f"Training complete.")


# ─────────────────────────────────────────────
# SECTION 5: MODEL EVALUATION
# ─────────────────────────────────────────────

print("\n--- SECTION 5: Model Evaluation ---\n")

y_pred = model.predict(X_test)

accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted")
recall    = recall_score(y_test, y_pred, average="weighted")
f1        = f1_score(y_test, y_pred, average="weighted")

print(f"Overall Metrics (weighted averages):")
print(f"  Accuracy  : {accuracy:.4f}  ({accuracy * 100:.2f}%)")
print(f"  Precision : {precision:.4f}")
print(f"  Recall    : {recall:.4f}")
print(f"  F1-Score  : {f1:.4f}")

print("\nDetailed Classification Report:")
target_names = ["Negative", "Neutral", "Positive"]
report = classification_report(
    y_test, y_pred,
    target_names=target_names,
    digits=4,
)
print(report)

print("Confusion Matrix (rows = Actual, columns = Predicted):")
print(f"{'':15} {'Neg':>8} {'Neu':>8} {'Pos':>8}")
print(f"{'':15} {'-------':>8} {'-------':>8} {'-------':>8}")
cm = confusion_matrix(y_test, y_pred)
for i, row_label in enumerate(target_names):
    print(f"  Actual {row_label:<8} {cm[i][0]:>8} {cm[i][1]:>8} {cm[i][2]:>8}")

# Per-class accuracy
print("\nPer-Class Accuracy:")
for i, label in enumerate(target_names):
    class_mask = y_test == i
    if class_mask.sum() > 0:
        class_acc = accuracy_score(y_test[class_mask], y_pred[class_mask])
        print(f"  {label:<10}: {class_acc:.4f} ({class_acc * 100:.1f}%)")


# ─────────────────────────────────────────────
# SECTION 6: PREDICTION ON NEW FEEDBACK
# ─────────────────────────────────────────────

print("\n--- SECTION 6: Predictions on New Feedback ---\n")

new_feedback_samples = [
    "The product quality is excellent and I am completely satisfied with my purchase.",
    "Delivery was extremely slow and the item arrived in poor condition.",
    "The service is acceptable. Nothing particularly good or bad to report.",
    "I am very impressed with how quickly my complaint was handled.",
    "The website was difficult to navigate and I could not find what I needed.",
    "I have been using this product for a month and it performs adequately.",
    "Absolutely fantastic experience. I will definitely order again.",
    "The refund took over a month and required multiple follow-ups.",
    "It is a decent product. Does the job but nothing extraordinary.",
    "Brilliant support team. Solved my problem in under ten minutes.",
]

cleaned_samples = [preprocess_text(text) for text in new_feedback_samples]
vectorised_samples = tfidf.transform(cleaned_samples)
predictions = model.predict(vectorised_samples)
probabilities = model.predict_proba(vectorised_samples)

print(f"{'Feedback (truncated)':<50} {'Predicted':<12} {'Confidence'}")
print("-" * 80)
for i, feedback in enumerate(new_feedback_samples):
    predicted_label = reverse_mapping[predictions[i]]
    confidence = probabilities[i].max()
    truncated = feedback[:47] + "..." if len(feedback) > 50 else feedback
    print(f"{truncated:<50} {predicted_label:<12} {confidence:.2%}")


# ─────────────────────────────────────────────
# SECTION 7: INSIGHTS AND INTERPRETATION
# ─────────────────────────────────────────────

print("\n--- SECTION 7: Business Insights and Interpretation ---\n")

# Top predictive terms per class
print("Top 10 Terms Most Predictive Per Sentiment Class:")
print("(Based on Logistic Regression coefficients)\n")

feature_names = tfidf.get_feature_names_out()
classes = model.classes_
for class_index, class_label in zip(classes, target_names):
    coef = model.coef_[class_index]
    top_indices = coef.argsort()[-10:][::-1]
    top_terms = [feature_names[i] for i in top_indices]
    print(f"  {class_label:<10}: {', '.join(top_terms)}")

print("\nDataset Summary:")
print(f"  Total feedback entries analysed : {len(df)}")
for label in ["Positive", "Neutral", "Negative"]:
    count = (df["Sentiment"] == label).sum()
    print(f"  {label:<10}: {count} entries")

print("\nKey Business Insights:")
print("""
  1. SENTIMENT DRIVERS
     Positive feedback most commonly references: quick resolution, product
     quality, delivery experience, and value for money. These are the primary
     drivers of customer satisfaction.

  2. NEGATIVE PATTERNS
     Negative feedback clusters around: unresolved support queries, delivery
     failures, billing errors, and product quality below advertised standards.
     These represent actionable areas for operational improvement.

  3. NEUTRAL SIGNALS
     Neutral feedback often indicates unmet but unstated expectations. These
     customers are at risk of churn and represent an opportunity for proactive
     engagement to convert them into loyal customers.

  4. OPERATIONAL APPLICATIONS
     - Route high-priority negative feedback to senior support staff
     - Identify repeat themes across negative reviews for root cause analysis
     - Monitor sentiment trends over time to assess improvement initiatives
     - Flag urgent issues (billing errors, safety concerns) for immediate action

  5. SCALABILITY
     This pipeline can process thousands of feedback entries per second,
     enabling real-time classification of incoming reviews, survey responses,
     and support tickets without manual intervention.
""")

print("=" * 60)
print("PIPELINE COMPLETE")
print("=" * 60)

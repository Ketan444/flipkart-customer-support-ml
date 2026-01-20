import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from preprocess import prepare_text

def train():
    # Load dataset
    df = pd.read_csv("../data/Customer_support_data.csv")

    # Prepare and clean text
    df = prepare_text(df)

    # Select features and target
    X = df["text"]
    y = df["category"]

    # Vectorization
    vectorizer = TfidfVectorizer(max_features=5000)
    X_vec = vectorizer.fit_transform(X)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_vec, y, test_size=0.2, random_state=42
    )

    # Train model
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)

    # Results
    print("\nModel Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    # Save model & vectorizer
    import joblib
    joblib.dump(model, "../model/random_forest_model.pkl")
    joblib.dump(vectorizer, "../model/vectorizer.pkl")

    print("\nFiles saved:")
    print("model/random_forest_model.pkl")
    print("model/vectorizer.pkl")

if __name__ == "__main__":
    train()

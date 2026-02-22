# sms_spam_detector.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    # 1. Load dataset (you can also create your own small csv of SMS)
    # Using a small sample dataset for demonstration
    data = {
        "label": ["ham", "spam", "ham", "ham", "spam", "spam", "ham", "ham", "spam", "ham"],
        "message": [
            "Hey, are we still meeting today?",
            "Congratulations! You won a free iPhone. Click here!",
            "Please call me when you get free.",
            "Let's have lunch tomorrow.",
            "You have won lottery! Claim now.",
            "Exclusive deal just for you, visit our site!",
            "Can you send me the notes?",
            "See you at the class.",
            "Get rich quick, join this scheme today.",
            "Good night, take care!"
        ]
    }
    df = pd.DataFrame(data)

    # Encode labels: spam=1, ham=0
    df['label_num'] = df['label'].map({'ham':0, 'spam':1})

    # 2. Split data
    X_train, X_test, y_train, y_test = train_test_split(
        df['message'], df['label_num'], test_size=0.3, random_state=42
    )

    # 3. Text vectorization (TF-IDF)
    vectorizer = TfidfVectorizer()
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # 4. Train model
    model = LogisticRegression()
    model.fit(X_train_tfidf, y_train)

    # 5. Predict and evaluate
    y_pred = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.2f}")
    print("Classification Report:\n", classification_report(y_test, y_pred, target_names=["ham", "spam"]))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Ham","Spam"], yticklabels=["Ham","Spam"])
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix - SMS Spam Detection")
    plt.savefig("sms_confusion_matrix.png")
    plt.show()

    # 6. Test on new messages
    samples = [
        "Win money now!!!",
        "Are you coming to class today?",
        "Free entry in a competition, click here to join!"
    ]
    samples_tfidf = vectorizer.transform(samples)
    preds = model.predict(samples_tfidf)
    for msg, p in zip(samples, preds):
        print(f"Message: {msg} --> Prediction: {'SPAM' if p==1 else 'HAM'}")

if __name__ == "__main__":
    main()

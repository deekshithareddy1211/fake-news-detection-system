# test_model.py
# ------------------------
# Load trained model + vectorizer
# Test news text samples

import pickle

# Load saved model and vectorizer
with open("news_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# ------------------------
# Function to predict
# ------------------------
def predict_news(article):
    X_input = vectorizer.transform([article])
    prediction = model.predict(X_input)[0]
    probabilities = model.predict_proba(X_input)[0]
    prob_dict = {
        "REAL": round(probabilities[model.classes_.tolist().index("REAL")], 3),
        "FAKE": round(probabilities[model.classes_.tolist().index("FAKE")], 3),
    }

    print("\nInput Article:\n", article)
    print("Prediction:", prediction)
    print("Probabilities:", prob_dict)

    return prediction, prob_dict

# ------------------------
# Example tests
# ------------------------
if __name__ == "__main__":
    # Example 1: Credible news
    article1 = """A new study from the World Health Organization (WHO) 
    confirms that regular physical activity reduces the risk of heart disease. 
    The findings were published in a peer-reviewed journal."""

    # Example 2: Misleading claim
    article2 = """Experts revealed shocking news, a viral post claims 
    that drinking only soda for a week can cure all illnesses."""

    # Run predictions
    predict_news(article1)
    predict_news(article2)

    # You can also allow user input
    while True:
        user_article = input("\nEnter your article (or type 'exit' to quit): ")
        if user_article.lower() == "exit":
            break
        predict_news(user_article)

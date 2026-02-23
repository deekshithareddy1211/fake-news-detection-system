from flask import Flask, render_template, request
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import re

app = Flask(__name__)

# ---------------- RULE-BASED DETECTOR ----------------
credible_sources = ["WHO", "World Health Organization", "Journal", "study", "research"]
sensational_words = ["shocking", "viral", "dangerous", "breaking", "unbelievable"]
vague_references = ["experts", "people", "post", "claims", "sources say"]
number_patterns = re.compile(r"\d+")

def credibility_score(article):
    score = 50
    article_lower = article.lower()

    for word in credible_sources:
        if word.lower() in article_lower:
            score += 10
    if number_patterns.search(article):
        score += 10
    for word in sensational_words:
        if word.lower() in article_lower:
            score -= 10
    for word in vague_references:
        if word.lower() in article_lower:
            score -= 5

    return max(0, min(100, score))

# ---------------- ML CLASSIFIER ----------------
texts = [
    "A new study from the World Health Organization confirms that physical activity reduces heart disease risk.",
    "Experts revealed shocking news, a viral post claims exercise is dangerous.",
    "NASA researchers published findings about water on Mars in a scientific journal.",
    "A random post on social media says aliens are already here and governments are hiding it."
]
labels = ["REAL", "FAKE", "REAL", "FAKE"]

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)
model = LogisticRegression()
model.fit(X, labels)

# ---------------- FLASK ROUTES ----------------
@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        article = request.form["article"]

        # Credibility score
        score = credibility_score(article)

        # ML prediction
        prediction = model.predict(vectorizer.transform([article]))[0]
        prob = model.predict_proba(vectorizer.transform([article]))[0]
        classes = model.classes_
        prob_dict = dict(zip(classes, [round(float(p), 2) for p in prob]))

        # Final verdict combining rule + ML
        if score >= 70 and prob_dict.get("REAL", 0) > prob_dict.get("FAKE", 0):
            final_label = "Likely REAL"
        elif score <= 30 and prob_dict.get("FAKE", 0) > prob_dict.get("REAL", 0):
            final_label = "Likely FAKE"
        else:
            final_label = "Needs Verification"

        result = {
            "text": article,
            "credibility": score,
            "ml_prediction": prediction,
            "probabilities": prob_dict,
            "final_label": final_label
        }

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)

# 📰 Fake News Detection System

A Machine Learning-based Fake News Detection System built using Python and deployed with Flask.
This project classifies news articles as **Real** or **Fake** using Natural Language Processing (NLP) techniques.

---

## 🚀 Project Overview

With the rapid spread of misinformation online, detecting fake news has become a critical problem.
This system uses text preprocessing and machine learning models to analyze news content and predict whether it is genuine or misleading.

The project includes:

* Model training pipeline
* Model evaluation
* Web-based interface for live predictions
* Pre-trained model deployment

---

## 🧠 Technologies Used

* Python
* Scikit-learn
* Pandas
* NumPy
* NLP (TF-IDF Vectorization)
* Flask (Web Deployment)
* HTML (Frontend Templates)

---

## 📂 Project Structure

```
fake-news-detection-system/
│
├── app.py                # Flask web application
├── train_model.py        # Model training script
├── test_model.py         # Model evaluation script
├── fake_news_detection.ipynb  # Notebook for experimentation
├── news_model.pkl        # Trained ML model
├── vectorizer.pkl        # TF-IDF vectorizer
├── data/                 # Dataset folder
├── templates/            # HTML templates for UI
└── README.md
```

---

## ⚙️ How It Works

1. News text is provided by the user.
2. Text is cleaned and preprocessed.
3. TF-IDF vectorization converts text into numerical format.
4. The trained model predicts:

   * **Real News**
   * **Fake News**
5. Result is displayed on the web interface.

---

## 🏗️ Model Training

The training process includes:

* Text preprocessing
* Stopword removal
* TF-IDF vectorization
* Model training using supervised learning
* Accuracy evaluation

You can retrain the model using:

```bash
python train_model.py
```

---

## 🌐 Running the Web Application

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Run the Flask app:

```bash
python app.py
```

3. Open browser and go to:

```
http://127.0.0.1:5000/
```

---

## 📊 Features

✔ Detects fake vs real news
✔ Trained ML model included
✔ Interactive web interface
✔ End-to-end ML pipeline
✔ Easy to retrain with new data

---

## 🔮 Future Improvements

* Deep Learning (LSTM / BERT-based model)
* Live news API integration
* Confidence score display
* Model performance dashboard
* Deployment on cloud (AWS / Render / Heroku)

---

## 📌 Applications

* Social media monitoring
* News validation platforms
* Journalism tools
* Media analytics systems

---

## 👨‍💻 Author

Developed as part of a Machine Learning & Web Deployment project demonstrating real-world NLP application.

---

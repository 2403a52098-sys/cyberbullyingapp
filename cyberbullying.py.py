import streamlit as st
import pandas as pd
import nltk
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

nltk.download('stopwords')
from nltk.corpus import stopwords

# Load dataset
data = pd.read_csv("data.csv")

# Preprocessing
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = text.lower()
    text = "".join([char for char in text if char not in string.punctuation])
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

data['clean'] = data['text'].apply(preprocess)

# TF-IDF
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data['clean'])
y = data['label']

# Model
model = LogisticRegression()
model.fit(X,y)

# UI
st.title("Cyberbullying Detection App")

user_input = st.text_area("Enter text")

if st.button("Predict"):
    clean = preprocess(user_input)
    vec = vectorizer.transform([clean])
    prediction = model.predict(vec)
    st.success(f"Prediction: {prediction[0]}")
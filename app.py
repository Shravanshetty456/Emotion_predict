
import streamlit as st
import joblib

data = joblib.load('emotion_model.pkl')

model = data['model']
tfidf_vect = data['tfidf']
emotion_numbers = data['emotion_numbers']

emotion_labels = {v: k for k, v in emotion_numbers.items()}

st.set_page_config(page_title="Emotion Detector", page_icon="😊")

st.title("😊 Human Emotion Detector")
st.write("Enter a sentence to detect your emotion.")

user_text = st.text_area(
    "Enter your text:",
    placeholder="I am feeling very happy today!"
)

if st.button("Predict Emotion"):
    if user_text.strip():
        vector = tfidf_vect.transform([user_text])
        prediction = model.predict(vector)[0]

        emotion = emotion_labels[prediction]

        st.success(f"Predicted Emotion: {emotion}")
    else:
        st.warning("Please enter some text.")

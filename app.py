import streamlit as st
import pickle

# first Streamlit command
st.set_page_config(page_title="Spam Checker")

# load vectorizer and model only once
@st.cache_resource
def load_objects():
    with open("vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    with open("spam_classifier.pkl", "rb") as f:
        model = pickle.load(f)
    return vectorizer, model

vectorizer, model = load_objects()

st.title("Spam Message Checker")

# single input box
email_input = st.text_input("Enter your message:")

# single button
if st.button("Predict"):
    if email_input.strip() == "":
        st.warning("Please enter a message")
    else:
        try:
            # step 1: text -> numeric features (2D sparse matrix)
            email_vector = vectorizer.transform([email_input])

            # step 2: predict using Naive Bayes
            prediction = model.predict(email_vector)[0]

            # show result
            if prediction == 1 or str(prediction).lower() == "spam":
                st.error("This is SPAM")
            else:
                st.success("This is NOT SPAM")

        except Exception as e:
            st.error("Error during prediction")
            st.code(str(e))

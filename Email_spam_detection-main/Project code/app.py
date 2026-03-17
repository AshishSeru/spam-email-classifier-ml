import streamlit as st
import pickle
import base64

# Load the trained model and vectorizer
datafile = pickle.load(open("training_data.pkl", "rb"))
classifier = datafile['classifier']
vectorizer = datafile['vectorizer']

# Create a text input for the user to enter a message
st.title("Spam Classifier")
st.markdown("Enter a message to classify as spam or ham:")
message = st.text_input("Message:")

# Create a button to classify the message
if st.button("Classify"):
    # Preprocess the input message
    processed_message = preprocess_input(message, vectorizer)
    # Classify the message
    result = classify_message(message, classifier, vectorizer)
    st.write("Classification result:", result)

# Function to download the trained model
def download_model(model):
    output_model = pickle.dumps(model)
    b64 = base64.b64encode(output_model).decode()
    href = f'<a href="data:file/output_model;base64,{b64}" download="model.pkl">Download Trained Model.pkl File</a>'
    st.markdown(href, unsafe_allow_html=True)

# Add a button to download the trained model
if st.button("Download Model"):
    download_model(classifier)
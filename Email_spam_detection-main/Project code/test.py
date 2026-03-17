#import all the modules
import chardet
import nltk
nltk.download("punkt")
from nltk.tokenize import word_tokenize
from nltk.stem import LancasterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split as ttsplit
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
import pickle
import numpy as np
# Load the dataset
from google.colab import drive
drive.mount('/content/drive')
file = "/content/drive/MyDrive/spam.csv"
with open(file, 'rb') as rawdata:
    result = chardet.detect(rawdata.read(100000))

# Read the dataset file
df = pd.read_csv(file, encoding='Windows-1252')
message_X = df.iloc[:, 1]  # EmailText column
labels_Y = df.iloc[:, 0]  # Label

# Stemming variable initialization
lstem = LancasterStemmer()

def mess(messages):
    message_x = []
    for me_x in messages:
        # Filter out other data except alphabets
        me_x = ''.join(filter(lambda mes: (mes.isalpha() or mes == " "), me_x))
        # Tokenize or split the messages into respective words
        words = word_tokenize(me_x)
        # Stem the words to their root words
        message_x += [' '.join([lstem.stem(word) for word in words])]
    return message_x

message_x = mess(message_X)
# Vectorization process for Machine learning Spam Filtering project
tfvec = TfidfVectorizer(stop_words='english')
# Vectorizing feature data
x_new = tfvec.fit_transform(message_x).toarray()

# Replace ham and spam label with 0 and 1 respectively
y_new = np.array(labels_Y.replace(to_replace=['ham', 'spam'], value=[0, 1]))

# Split the dataset into training and testing parts
x_train, x_test, y_train, y_test = ttsplit(x_new, y_new, test_size=0.2, shuffle=True)
# Use Random Forest classifier to fit the model for training process
classifier = RandomForestClassifier()
classifier.fit(x_train, y_train)

# Store the classifier as well as messages feature for prediction
pickle.dump({'classifier': classifier, 'message_x': message_x, 'vectorizer': tfvec}, open("training_data.pkl", "wb"))



# Function to preprocess user input
def preprocess_input(text, vectorizer):
    return vectorizer.transform([text]).toarray()  # Convert sparse matrix to dense array

# Function to classify the message
def classify_message(message, model, vectorizer):
    processed_message = preprocess_input(message, vectorizer)
    prob_spam = model.predict_proba(processed_message)[0, 1]  # Probability of being spam
    return "spam" if prob_spam >= 0.5 else "ham"  # Threshold for classifying as spam

# Load the trained classifier and vectorizer
datafile = pickle.load(open("training_data.pkl", "rb"))
classifier = datafile['classifier']
vectorizer = datafile['vectorizer']
# Load the dataset
from google.colab import drive
drive.mount('/content/drive')
file = "/content/drive/MyDrive/spam.csv"
with open(file, 'rb') as rawdata:
    result = chardet.detect(rawdata.read(100000))

# Read the dataset file
df = pd.read_csv(file, encoding='Windows-1252')
message_X = df.iloc[:, 1]  # EmailText column
labels_Y = df.iloc[:, 0]  # Label

# Stemming variable initialization
lstem = LancasterStemmer()

def mess(messages):
    message_x = []
    for me_x in messages:
        # Filter out other data except alphabets
        me_x = ''.join(filter(lambda mes: (mes.isalpha() or mes == " "), me_x))
        # Tokenize or split the messages into respective words
        words = word_tokenize(me_x)
        # Stem the words to their root words
        message_x += [' '.join([lstem.stem(word) for word in words])]
    return message_x

message_x = mess(message_X)
# Vectorization process for Machine learning Spam Filtering project
tfvec = TfidfVectorizer(stop_words='english')
# Vectorizing feature data
x_new = tfvec.fit_transform(message_x).toarray()

# Replace ham and spam label with 0 and 1 respectively
y_new = np.array(labels_Y.replace(to_replace=['ham', 'spam'], value=[0, 1]))

# Split the dataset into training and testing parts
x_train, x_test, y_train, y_test = ttsplit(x_new, y_new, test_size=0.2, shuffle=True)
# Use Random Forest classifier to fit the model for training process
classifier = RandomForestClassifier()
classifier.fit(x_train, y_train)

# Store the classifier as well as messages feature for prediction
pickle.dump({'classifier': classifier, 'message_x': message_x, 'vectorizer': tfvec}, open("training_data.pkl", "wb"))



# Function to preprocess user input
def preprocess_input(text, vectorizer):
    return vectorizer.transform([text]).toarray()  # Convert sparse matrix to dense array

# Function to classify the message
def classify_message(message, model, vectorizer):
    processed_message = preprocess_input(message, vectorizer)
    prob_spam = model.predict_proba(processed_message)[0, 1]  # Probability of being spam
    return "spam" if prob_spam >= 0.5 else "ham"  # Threshold for classifying as spam

# Load the trained classifier and vectorizer
datafile = pickle.load(open("training_data.pkl", "rb"))
classifier = datafile['classifier']
vectorizer = datafile['vectorizer']
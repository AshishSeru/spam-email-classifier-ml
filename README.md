# Spam Email Classifier (Machine Learning)

This project implements a machine learning based email spam classification system using classical supervised learning techniques. The objective is to distinguish between spam and legitimate (ham) emails through text preprocessing, feature extraction, and predictive modelling.

## Project Overview

Email spam detection is a fundamental classification problem in machine learning and natural language processing. This project demonstrates a complete pipeline including:

- Data preprocessing and cleaning  
- Feature extraction from text  
- Model training using supervised learning  
- Performance evaluation  
- Basic inference implementation  

The focus of the project is to understand the behaviour of traditional machine learning algorithms in text classification tasks.

## Dataset

The dataset consists of labelled email messages categorised as:

- Spam  
- Ham (Non-spam)

Text preprocessing techniques such as tokenisation and vectorisation were applied before model training.

## Machine Learning Model

The primary model used in this project is:

- Random Forest Classifier  

Additional experimentation scripts are included for:

- Model comparison  
- Feature engineering exploration  

## Workflow

The machine learning workflow followed in this project:

1. Load and inspect dataset  
2. Text preprocessing and cleaning  
3. Feature extraction  
4. Model training  
5. Model evaluation  
6. Prediction on new inputs  

## Project Structure
Project code/
RandomForest.ipynb
app.py
test.py
training_data.pkl

other/
model training scripts
experimental files


## Results

The model demonstrates effective performance in distinguishing spam from legitimate emails. Ensemble methods such as Random Forest provide improved robustness compared to simple classifiers due to their ability to capture non-linear patterns in text features.

## Future Improvements

Possible improvements include:

- Deep learning based text classification  
- Hyperparameter optimisation  
- Deployment as web API  
- Real-time email filtering integration  
- Transformer-based NLP models  

## Technologies Used

- Python  
- Scikit-learn  
- Pandas  
- NumPy  
- Jupyter Notebook  

## Learning Outcome

This project demonstrates practical understanding of:

- Supervised learning for NLP tasks  
- Feature engineering in text data  
- Ensemble learning methods  
- End-to-end machine learning workflow  

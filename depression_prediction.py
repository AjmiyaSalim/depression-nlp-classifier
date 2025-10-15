import streamlit as st
import pandas as pd
import re
import nltk
from nltk import TweetTokenizer
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import VotingClassifier, RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

nltk.download('stopwords')
sw = set(stopwords.words('english'))

nltk.download('wordnet')
lem = WordNetLemmatizer()

tk = TweetTokenizer()

def preprocess_text(text):
    text = re.sub(r'http\S+|#\S+|@\S+', ' ', text)
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)
    text = re.sub(r'[^0-9a-zA-Z]+', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = tk.tokenize(text)
    tokens = [lem.lemmatize(token.lower()) for token in tokens if token.lower() not in sw]
    return " ".join(tokens)

@st.cache_resource
def load_train_model():
    data = pd.read_csv('depression_dataset_reddit_cleaned.csv')
    X = data['clean_text'].apply(preprocess_text)
    y = data['is_depression']

    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y,test_size=0.2, random_state=42)

    tf = TfidfVectorizer(max_features=10000, ngram_range=(1,3), sublinear_tf=True,min_df=3, max_df=0.8)
    X_train_tfidf = tf.fit_transform(X_train)
    X_test_tfidf = tf.transform(X_test)

    nb_model = MultinomialNB()
    lr_model = LogisticRegression(C=0.5, class_weight='balanced', max_iter=1000, solver='liblinear', random_state=42)
    rf_model = RandomForestClassifier(n_estimators=400, max_depth=20, criterion='gini',class_weight={0:1, 1:1.5}, random_state=42)
    svm_model = CalibratedClassifierCV(LinearSVC(class_weight='balanced', random_state=42, max_iter=5000))

    voting_clf = VotingClassifier(
        estimators=[('nb', nb_model), ('lr', lr_model), ('rf', rf_model), ('svm', svm_model)],
        voting='soft',
        weights=[1, 3, 3, 2]
    )

    voting_clf.fit(X_train_tfidf, y_train)

    return tf, voting_clf, X_train_tfidf, X_test_tfidf, y_train, y_test

tf, voting_clf, X_train_tfidf, X_test_tfidf, y_train, y_test = load_train_model()

if 'history' not in st.session_state:
    st.session_state['history'] = pd.DataFrame(columns=['Input', 'Prediction', 'Confidence'])
if 'feedback' not in st.session_state:
    st.session_state['feedback'] = []

def get_dynamic_message(user_text, label):
    if label == 1:
        return f"Oh! You seem down. Remember to take care of yourself, talk to someone you trust, or try small steps to feel better."
    else:
        return f" Great! Keep enjoying your day and spreading positivity!"

    
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "History", "Evaluation Info", "Feedback"])


# HOME PAGE

if page == "Home":
    st.title("Depression Detection ")
    user_input = st.text_area("Enter a statement to analyze:")

    if st.button("Predict"):
        if user_input.strip() != "":
            cleaned = preprocess_text(user_input)
            user_tfidf = tf.transform([cleaned])
            proba = voting_clf.predict_proba(user_tfidf)[0]
           
            depression_threshold = 0.35  
            prediction = 1 if proba[1] > depression_threshold else 0
            confidence = proba[prediction] * 100
        
        # Contents add to history
            st.session_state['history'] = pd.concat([
            st.session_state['history'],
            pd.DataFrame([[user_input, prediction, confidence]],
                         columns=['Input', 'Prediction', 'Confidence'])
            ], ignore_index=True)
        
            if prediction == 1:
                st.error(f"Prediction: Depressed (Confidence: {confidence:.2f}%)")
            else:
                st.success(f"Prediction: Not Depressed (Confidence: {confidence:.2f}%)")
        
            if 45 <= proba[1]*100 <= 55:
                st.warning("⚠️ The model is unsure about this prediction. Please interpret cautiously.")
        
            message = get_dynamic_message(user_input, prediction)
            st.info(message)



# HISTORY PAGE

elif page == "History":
    st.title("Prediction History ")
    st.dataframe(st.session_state['history'])
    if not st.session_state['history'].empty:
        st.bar_chart(st.session_state['history']['Prediction'].value_counts())


# EVALUATION INFO PAGE

elif page == "Evaluation Info":
    st.title("Model Evaluation ")
    y_pred_test = voting_clf.predict(X_test_tfidf)
    st.write(f"Test Accuracy: {accuracy_score(y_test, y_pred_test):.4f}")
    st.text("Classification Report:")
    st.text(classification_report(y_test, y_pred_test))

    st.text("Confusion Matrix:")
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred_test, cmap='Blues', ax=ax)
    st.pyplot(fig)


# FEEDBACK PAGE

elif page == "Feedback":
    st.title("Feedback ")
    feedback_input = st.text_area("Write your feedback or review here:")
    if st.button("Submit Feedback"):
        if feedback_input.strip() != "":
            st.session_state['feedback'].append(feedback_input.strip())
            st.success("Feedback submitted! Thank you.")
    if st.session_state['feedback']:
        st.subheader("Previous Feedback")
        for fb in st.session_state['feedback']:
            st.write(f"- {fb}")

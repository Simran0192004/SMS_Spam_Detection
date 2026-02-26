#Problem Statement:Build an Al model that can classify SMS messages as
#spam or legitimate. Use techniques like TF-IDF or
#word embeddings with classifiers like Naive Bayes,
#Logistic Regression, or Support Vector Machines to
#identify spam messages.

#Importing necessary libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import string
import seaborn as sns

import nltk
nltk.download('stopwords')
from nltk.corpus import stopwords
from textblob import TextBlob
from nltk.stem import WordNetLemmatizer
nltk.download('wordnet')
from nltk.tokenize import sent_tokenize, word_tokenize
import gensim
from gensim.models import Word2Vec
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score, ConfusionMatrixDisplay

#Loading the dataset
df=pd.read_csv('spam.csv', encoding='latin-1')
X=df['v2']
Y=df['v1'] 

#----------------------------------------Text preprocessing-------------------------------------------

#Lowercasing
X=X.str.lower()

#Removing the punctuations
punctuations = string.punctuation

def tokenize_text(text):
    return word_tokenize(text)

def remove_punctuation(text):
    new_text=[]
    for word in tokenize_text(text):
        if word not in punctuations:
            new_text.append(word)
    return ' '.join(new_text)

X=X.apply(remove_punctuation)

#Removing the stopwords
stpwrd=set(stopwords.words('english'))
def remove_stopwords(text):
    new_text=[]
    for word in text.split():
        if word not in stpwrd:
            new_text.append(word)
    return ' '.join(new_text)

X=X.apply(remove_stopwords)

#Lemmatization
wordlem=WordNetLemmatizer()

def word_lem(text):
    new_text=[]
    for word in text.split():
        new_text.append(wordlem.lemmatize(word))
    return ' '.join(new_text)

X=X.apply(word_lem)

#Applying the Word Embedding technique
def word_tokenization(text):
    return word_tokenize(text)

X=X.apply(word_tokenization)

model = Word2Vec(
    sentences=X,
    vector_size=100,
    window=5,
    min_count=2,
    workers=4
)

print(model.wv.most_similar('free'))
print(model.wv['win'])


def message_vector(tokens, model):
    vectors = []
    for word in tokens:
        if word in model.wv:
            vectors.append(model.wv[word])
    if len(vectors) == 0:
        return np.zeros(model.vector_size)
    return np.mean(vectors, axis=0)

X = np.array([message_vector(tokens, model) for tokens in X])

Y = Y.map({'ham': 0, 'spam': 1})

#Splitting the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

#Training the Model
models={
    'random_forest': RandomForestClassifier(n_estimators=100, class_weight='balanced'),
    'logistic_regression': LogisticRegression(max_iter=2000, C=1.5, n_jobs=-1),
    'linear_svc': LinearSVC(class_weight='balanced')

}

results={}

for model_name in models:
    model=models[model_name]
    model.fit(X_train, y_train)
    print(f"{model_name} trained successfully")
    Y_pred=model.predict(X_test)
    results[model_name] = {
        "accuracy": accuracy_score(y_test, Y_pred),
        "precision": precision_score(y_test, Y_pred, average='weighted'),
        "recall": recall_score(y_test, Y_pred, average='weighted'),
        "macro_f1": f1_score(y_test, Y_pred, average='macro')
    }

results_df = pd.DataFrame(results).T
print(results_df.sort_values("macro_f1", ascending=False))
print('\n')
best_model_name = results_df['macro_f1'].idxmax()
print("Best model:", best_model_name)
print('\n')
cm = confusion_matrix(y_test, Y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=models[best_model_name].classes_
    
)

disp.plot(xticks_rotation=45)
plt.title(f"Confusion Matrix - {best_model_name}")
plt.show()
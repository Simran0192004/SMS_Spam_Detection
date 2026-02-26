# 📩 SMS Spam Detection using Word2Vec & Machine Learning

An end-to-end **Natural Language Processing (NLP)** project that classifies SMS messages as **Spam** or **Ham** using **Word2Vec embeddings** and multiple Machine Learning models.

---

## 🚀 Project Overview

Spam detection is a classic NLP classification problem.

In this project:

- Raw SMS messages are cleaned and preprocessed
- Word2Vec is used to generate dense word embeddings
- Each message is converted into a fixed-length vector
- Multiple ML models are trained and compared
- The best model is selected using **Macro F1 Score**
- A confusion matrix is generated for performance evaluation

---

## 📂 Dataset

This project uses the **SMS Spam Collection Dataset** from the UCI Machine Learning Repository.

🔗 Dataset Link:  
https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset

**Dataset Details:**

- Total Messages: 5,575  
- Classes:
  - `ham` → Legitimate messages  
  - `spam` → Unwanted/promotional messages  

Columns:
- `v1` → Label  
- `v2` → Message text  

---

## 🧠 Project Pipeline

### 1️⃣ Text Preprocessing

The following preprocessing steps were applied:

- Lowercasing
- Removing punctuation
- Removing stopwords (NLTK)
- Lemmatization (WordNet)
- Tokenization

This ensures the text is normalized and noise-free before embedding.

---

### 2️⃣ Word Embedding – Word2Vec

Instead of TF-IDF, this project uses **Word2Vec (Gensim)** to generate 100-dimensional dense vector representations of words.

To represent a complete SMS message:

- Each word is converted into its embedding
- The average of all word vectors in the message is computed
- This produces a fixed-length numerical feature vector

---

### 3️⃣ Model Training

The following machine learning models were trained and evaluated:

- Random Forest (with class balancing)
- Logistic Regression
- Linear Support Vector Classifier (Linear SVC)

---

### 4️⃣ Model Evaluation Metrics

Models were evaluated using:

- **Accuracy**
- **Precision**
- **Recall**
- **Macro F1 Score**
- **Confusion Matrix**

The best model was selected based on **Macro F1 Score**, which is ideal for imbalanced classification problems.

---

## 📊 Confusion Matrix

The confusion matrix visualizes:

- True Positives (Spam correctly detected)
- True Negatives (Ham correctly detected)
- False Positives (Ham incorrectly classified as Spam)
- False Negatives (Spam incorrectly classified as Ham)

```python
plt.savefig("confusion_matrix.png")
```

Then include it in this README:

```markdown
![Confusion Matrix](Confusion_Matrix-RandomForestmain.png)
```

---

## 📁 Project Structure

```
SMS-Spam-Detection/
│
├── main.py
├── spam.csv
├── confusion_matrix.png
├── requirements.txt
└── README.md
```

---

## 📌 Key Learning Highlights

- Complete NLP preprocessing pipeline
- Word2Vec embedding implementation
- Feature engineering using averaged embeddings
- Handling class imbalance
- Model comparison strategy
- Confusion matrix interpretation

---

## 🔮 Future Improvements

- Compare performance with TF-IDF
- Hyperparameter tuning
- Use pre-trained embeddings (GloVe / FastText)
- Implement deep learning (LSTM / Transformers)
- Deploy as a web application

---

## 👨‍💻 Author

**Your Name**  
GitHub: https://github.com/Simran0192004  
LinkedIn: https://www.linkedin.com/in/simran-singh-a418922b8/

---

⭐ If you found this project useful, feel free to star the repository!

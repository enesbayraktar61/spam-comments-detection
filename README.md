# spam_comments_detection (Binary Classification)

This project focuses on detecting whether a user comment is **Spam** or **Not Spam**
using machine learning and natural language processing techniques.
The final model is trained using TF-IDF features combined with Logistic Regression
and deployed as an interactive Streamlit web application.

---

## Project Overview

- **Problem Type:** Binary Classification  
- **Project Name:** spam_comments_detection  
- **Target Variable:** `CLASS`  
  - `0` → Not Spam  
  - `1` → Spam  
- **Model:** TF-IDF Vectorizer + Logistic Regression  
- **Deployment:** Streamlit app deployed on Hugging Face Spaces  

---

## Dataset Description

The dataset consists of YouTube comments with labeled spam information.

**Columns:**
- `CONTENT` – text of the comment  
- `CLASS` – spam label (0 = Not Spam, 1 = Spam)

---

## Project Structure

spam_comments_detection/
├── app.py
├── requirements.txt
├── models/
│ ├── spam_comments_logreg_pipeline.joblib
│ └── training_columns.json
├── notebooks/
│ └── spam_comments_detection.ipynb
└── README.md


---

## Methodology

### Exploratory Data Analysis (EDA)
- Inspected class distribution  
- Analyzed text length characteristics  

### Preprocessing (NLP)
- Train/test split with stratification  
- Text vectorization using **TF-IDF**

### Modeling
- **Final Model:** Logistic Regression  
- **Comparison Model:** Multinomial Naive Bayes  
- Logistic Regression achieved higher overall performance and better precision.

### Evaluation Metrics
- Accuracy  
- Precision  
- Recall  
- F1 Score  

---

## Deployment

- The complete pipeline (TF-IDF + classifier) was saved using `joblib`.
- A Streamlit app enables real-time spam comment detection.
- The application is deployed on Hugging Face Spaces.

---

Conclusion

This project demonstrates a complete end-to-end NLP classification workflow,
from text preprocessing and model training to evaluation and deployment.

The TF-IDF + Logistic Regression approach provides a lightweight yet effective solution
for detecting spam comments in real-world moderation scenarios.

---

Future Improvements

Hyperparameter tuning

Support for multilingual comments

Advanced models (Linear SVM, Gradient Boosting, Transformer-based classifiers)

---


## How to Run Locally

```bash
git clone https://github.com/enesbayraktar61/spam-comments-detection.git
cd spam-comments-detection
pip install -r requirements.txt
streamlit run app.py

# Sentiment Analysis — Bag of Words vs TF-IDF

## Project Overview
A complete sentiment analysis system that compares two popular text feature
extraction techniques: Bag of Words (BoW) and TF-IDF (Term Frequency–Inverse
Document Frequency) using Logistic Regression on the NLTK Movie Reviews corpus.

## Dataset
- **Source:** NLTK Movie Reviews Corpus
- **Total Reviews:** 2000
- **Positive Reviews:** 1000
- **Negative Reviews:** 1000
- **Class Balance:** 50% Positive / 50% Negative

## Project Structure

    sentiment_analysis_project/
    ├── data/
    ├── src/
    │   ├── preprocessing.py       
    │   ├── feature_extraction.py  
    │   ├── train_bow.py           
    │   ├── train_tfidf.py         
    │   ├── evaluation.py          
    │   └── utils.py               
    ├── notebooks/
    │   └── sentiment_analysis.ipynb
    ├── results/
    │   ├── class_distribution.png
    │   ├── confusion_matrices.png
    │   ├── metrics_comparison.png
    │   └── feature_importance.png
    ├── requirements.txt
    └── .gitignore

## Installation

**1. Clone the repository**
```bash
git clone https://github.com/javeriakhalid15/sentiment-analysis-bow-tfidf.git
cd sentiment-analysis-bow-tfidf
```

**2. Create virtual environment**
```bash
python -m venv venv
venv\Scripts\activate
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Download NLTK data**
```bash
python -c "import nltk; nltk.download('movie_reviews'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('punkt')"
```

**5. Run the notebook**
```bash
cd notebooks
jupyter notebook
```

## Methodology
1. **Data Exploration** — Load and analyze 2000 movie reviews
2. **Preprocessing** — Lowercase, remove punctuation, tokenize, remove stopwords, lemmatize
3. **Feature Extraction** — Convert text to numerical vectors using BoW and TF-IDF
4. **Model Training** — Train Logistic Regression on both feature sets
5. **Evaluation** — Compare models using Accuracy, Precision, Recall, F1-score
6. **Feature Analysis** — Identify top positive and negative words

## Results Summary

| Metric    | BoW    | TF-IDF |
|-----------|--------|--------|
| Accuracy  | 0.8500 | 0.8575 |
| Precision | 0.8500 | 0.8575 |
| Recall    | 0.8500 | 0.8575 |
| F1 Score  | 0.8500 | 0.8575 |

TF-IDF outperforms BoW by downweighting common uninformative words
and upweighting rare discriminative ones.

## Screenshots

### Class Distribution
![Class Distribution](sentiment_analysis_project/results/class_distribution.png)

### Confusion Matrices
![Confusion Matrices](sentiment_analysis_project/results/confusion_matrices.png)

### Performance Comparison
![Metrics Comparison](sentiment_analysis_project/results/metrics_comparison.png)

### Feature Importance
![Feature Importance](sentiment_analysis_project/results/feature_importance.png)

## Technologies Used
- Python 3.10
- NLTK
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Joblib

## Author
**Javeria Khalid**
Riphah University  Bachelor of Science in Artificial Intelligence 
4th Semester - Programming for AI

## GitHub Repository
https://github.com/javeriakhalid15/sentiment-analysis-bow-tfidf

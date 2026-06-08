import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def get_metrics(y_true, y_pred):
    return {
        'Accuracy' : round(accuracy_score(y_true, y_pred),  4),
        'Precision': round(precision_score(y_true, y_pred), 4),
        'Recall'   : round(recall_score(y_true, y_pred),    4),
        'F1 Score' : round(f1_score(y_true, y_pred),        4),
    }


def comparison_table(bow_metrics, tfidf_metrics):
    df = pd.DataFrame({
        'Metric' : list(bow_metrics.keys()),
        'BoW'    : list(bow_metrics.values()),
        'TF-IDF' : list(tfidf_metrics.values()),
    })
    print(df.to_string(index=False))
    return df
import joblib
from sklearn.linear_model import LogisticRegression


def train_tfidf_model(X_train, y_train, save_path='results/tfidf_model.pkl'):
    model = LogisticRegression(max_iter=1000, random_state=42, C=1.0)
    model.fit(X_train, y_train)
    joblib.dump(model, save_path)
    print(f'TF-IDF model saved to {save_path}')
    return model
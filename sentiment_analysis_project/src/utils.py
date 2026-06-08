import joblib


def save_model(model, path):
    joblib.dump(model, path)
    print(f'Saved: {path}')


def load_model(path):
    return joblib.load(path)
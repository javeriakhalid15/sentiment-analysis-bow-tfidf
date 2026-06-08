import re
import string
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()


def step_lowercase(text):
    return text.lower()

def step_remove_punctuation(text):
    return text.translate(str.maketrans('', '', string.punctuation))

def step_remove_special_chars(text):
    return re.sub(r'[^a-z\s]', '', text)

def step_tokenize(text):
    return word_tokenize(text)

def step_remove_stopwords(tokens):
    return [t for t in tokens if t not in stop_words and len(t) > 1]

def step_lemmatize(tokens):
    return [lemmatizer.lemmatize(t) for t in tokens]

def full_preprocess(text):
    text   = step_lowercase(text)
    text   = step_remove_punctuation(text)
    text   = step_remove_special_chars(text)
    tokens = step_tokenize(text)
    tokens = step_remove_stopwords(tokens)
    tokens = step_lemmatize(tokens)
    return ' '.join(tokens)
import nltk
from nltk.corpus import stopwords
import string

# Download stopwords once
nltk.download('stopwords')

STOPWORDS = set(stopwords.words('english'))

def clean_text(text):
    if isinstance(text, str):
        text = text.lower()  # lowercase
        text = text.translate(str.maketrans('', '', string.punctuation))  # remove punctuation
        words = [word for word in text.split() if word not in STOPWORDS]  # remove stopwords
        return " ".join(words)
    else:
        return ""

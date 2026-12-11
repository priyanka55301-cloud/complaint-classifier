import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

for pkg in ["punkt_tab", "stopwords", "wordnet"]:
    nltk.download(pkg, quiet=True)

stop_words = set(stopwords.words("english")) - {"not", "no", "never"}
lemmatizer = WordNetLemmatizer()

def preprocess(text):
    text = re.sub(r"[^a-z\s]", " ", text.lower())      # sirf letters rakho
    words = word_tokenize(text)                        # words mein todo
    words = [w for w in words if w not in stop_words]  # faltu words hatao
    words = [lemmatizer.lemmatize(lemmatizer.lemmatize(w), pos="v") for w in words]  # root word
    return " ".join(words)
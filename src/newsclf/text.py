import re
from collections.abc import Callable

import nltk
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer, WordNetLemmatizer


def make_cleaner(cfg) -> Callable[[str], str]:
    """Build the cleaning function described by the preprocess section of the config."""
    if cfg.nltk_dir not in nltk.data.path:
        nltk.data.path.insert(0, cfg.nltk_dir)
    stop = set(stopwords.words("english")) - set(cfg.keep_words)
    normalise = {
        "lemma": WordNetLemmatizer().lemmatize,
        "stem": SnowballStemmer("english").stem,
        "none": lambda word: word,
    }[cfg.method]

    def clean(text: str) -> str:
        words = re.findall("[a-z]+", text.lower())
        return " ".join(normalise(w) for w in words if len(w) >= cfg.min_length and w not in stop)

    return clean

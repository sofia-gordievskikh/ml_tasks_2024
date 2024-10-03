from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline


texts = [
    "good nice cool movie",
    "bad boring film",
    "great plot and good acting",
    "very bad and slow",
    "nice story",
    "boring boring boring",
    "cool and funny",
    "bad actors",
    "good film",
    "slow plot",
]
labels = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]

X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.3, random_state=4, stratify=labels
)

pipe = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2)),
    LogisticRegression(),
)
pipe.fit(X_train, y_train)
pred = pipe.predict(X_test)

print(classification_report(y_test, pred, zero_division=0))

# TODO: нормальный датасет и русский текст

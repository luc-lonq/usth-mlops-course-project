from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import load_npz
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline


def train_classic(cfg, train, out: Path) -> float:
    """Fit a scikit-learn model, save it with its TF-IDF, return the cross-validated accuracy."""
    if cfg.model.name == "logreg":
        model = LogisticRegression(alpha=1 / cfg.model.C, max_iter=cfg.model.max_iter)
    else:
        model = MultinomialNB(alpha=cfg.model.alpha)
    features = Path(cfg.data.features_dir)
    X, y = load_npz(features / "train.npz"), train["category"]
    score = cross_val_score(model, X, y, cv=cfg.model.cv_folds).mean()
    model.fit(X, y)
    joblib.dump(
        make_pipeline(joblib.load(features / "vectorizer.joblib"), model), out / "model.joblib"
    )
    return score


def train_lstm(cfg, train, out: Path) -> float:
    """Fit the LSTM, save it, return the accuracy on the part of train kept for validation."""
    import keras
    import tensorflow as tf
    from keras import layers

    keras.utils.set_random_seed(cfg.seed)
    tf.config.experimental.enable_op_determinism()

    m = cfg.model
    y = train["category"].map(list(cfg.data.labels).index)
    X_fit, X_val, y_fit, y_val = train_test_split(
        train["text"], y, test_size=m.val_size, stratify=y, random_state=cfg.seed
    )
    # Long articles lose their end, not their title and first lines.
    vectorize = layers.TextVectorization(
        max_tokens=m.vocab_size, standardize=None, output_sequence_length=m.max_len
    )
    vectorize.adapt(tf.constant(X_fit))
    core = keras.Sequential(
        [
            layers.Embedding(m.vocab_size, m.emb_dim, mask_zero=True),
            layers.SpatialDropout1D(m.dropout),
            layers.Bidirectional(layers.LSTM(m.units)),
            layers.Dropout(m.dropout),
            layers.Dense(m.dense_units, activation="relu"),
            layers.Dropout(m.dropout),
            layers.Dense(len(cfg.data.labels), activation="softmax"),
        ]
    )
    core.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    history = core.fit(
        vectorize(tf.constant(X_fit)),
        y_fit.to_numpy(),
        validation_data=(vectorize(tf.constant(X_val)), y_val.to_numpy()),
        epochs=m.epochs,
        batch_size=m.batch_size,
        callbacks=[keras.callbacks.EarlyStopping(patience=m.patience, restore_best_weights=True)],
        verbose=2,
    ).history
    keras.Sequential([keras.Input((), dtype="string"), vectorize, core]).save(out / "model.keras")
    return history["val_accuracy"][int(np.argmin(history["val_loss"]))]


def predict(cfg, texts):
    """Predict the labels of cleaned texts with the model saved in output_dir."""
    out = Path(cfg.output_dir)
    if cfg.model.name != "lstm":
        return joblib.load(out / "model.joblib").predict(texts)

    import keras
    import tensorflow as tf

    scores = keras.models.load_model(out / "model.keras").predict(tf.constant(texts), verbose=0)
    return np.array(cfg.data.labels)[scores.argmax(axis=1)]

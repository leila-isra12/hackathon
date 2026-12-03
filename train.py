"""Steps 4-5: train a 3-class sentiment model on train.csv (CPU only) and write submission.csv.

Pipeline:
  1. normalise text (NFKC, lowercase, URLs, Arabic diacritics/tatweel/letter variants, repeated letters)
  2. TF-IDF char_wb 2-5 grams + word 1-2 grams (emojis/punctuation kept as tokens)
  3. 5-fold stratified CV of LogisticRegression / LinearSVC (class_weight=balanced, a few C values)
  4. candidates: best single models, LR+SVC ensemble, optional sentence embeddings (--embeddings)
  5. per-class bias (neutral/negative) tuned on out-of-fold scores, kept only if CV macro F1 rises
  6. refit on all data, predict test.csv, validate and write submission.csv

Usage:
    python train.py                 # TF-IDF models only
    python train.py --embeddings    # also paraphrase-multilingual-MiniLM (needs sentence-transformers)
"""
import argparse
import re
import time
import unicodedata

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

LABELS = np.array(["negative", "neutral", "positive"])
SEED = 42

# ---------------------------------------------------------------- 1. normalisation
URL = re.compile(r"https?://\S+|www\.\S+")
AR_DIACRITICS = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
TATWEEL = "ـ"
REPEATS = re.compile(r"(.)\1{2,}")  # 3+ identical chars -> 2 ("trooop" -> "troop", "!!!!" -> "!!")


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", str(text)).lower()
    t = URL.sub(" ", t)
    t = AR_DIACRITICS.sub("", t).replace(TATWEEL, "")
    t = re.sub("[إأآٱ]", "ا", t)  # alef variants -> bare alef
    t = t.replace("ى", "ي").replace("ة", "ه")  # alef maqsura -> ya, ta marbuta -> ha
    t = REPEATS.sub(r"\1\1", t)
    return re.sub(r"\s+", " ", t).strip()  # emojis are left untouched


# ---------------------------------------------------------------- 2. features
def make_vectorizers():
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True,
                           lowercase=False, max_features=300_000)
    # words, plus every non-space symbol (emoji, "!", "?") as its own token
    word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True,
                           lowercase=False, token_pattern=r"\w+|[^\w\s]")
    return char, word


def tfidf_fit_transform(train_texts, other_texts):
    char, word = make_vectorizers()
    xtr = hstack([char.fit_transform(train_texts), word.fit_transform(train_texts)]).tocsr()
    xo = hstack([char.transform(other_texts), word.transform(other_texts)]).tocsr()
    return xtr, xo


# ---------------------------------------------------------------- 3. models
MODELS = {
    **{f"lr_C{c}": (lambda c=c: LogisticRegression(C=c, class_weight="balanced", max_iter=3000)) for c in (2, 5, 10, 20)},
    **{f"svc_C{c}": (lambda c=c: LinearSVC(C=c, class_weight="balanced")) for c in (0.1, 0.3, 1.0)},
}


def scores(model, x):
    """Class scores in LABELS order, as probabilities (softmax of SVC margins)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)
    s = model.decision_function(x)
    e = np.exp(s - s.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def macro_f1(y, p):
    return f1_score(y, LABELS[p.argmax(1)], labels=LABELS, average="macro", zero_division=0)


def with_bias(p, b_neg, b_neu):
    return np.log(p + 1e-9) + np.array([b_neg, b_neu, 0.0])


# ---------------------------------------------------------------- embeddings (optional)
def embed(texts, cache):
    """Multilingual sentence embeddings, cached to .npy (CPU)."""
    try:
        return np.load(cache)
    except FileNotFoundError:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device="cpu")
        e = m.encode(list(texts), batch_size=64, show_progress_bar=True, normalize_embeddings=True)
        np.save(cache, e)
        return e


# ---------------------------------------------------------------- main
def main(use_emb):
    t0 = time.time()
    train = pd.read_csv("train.csv")
    test = pd.read_csv("test.csv")
    train = train[train["sentiment"].isin(LABELS)].reset_index(drop=True)
    xt, xs = train["review"].map(normalize), test["review"].map(normalize)
    y = train["sentiment"].to_numpy()
    print(f"train {len(train)} | test {len(test)} | labels {train['sentiment'].value_counts().to_dict()}")

    k = min(5, train["sentiment"].value_counts().min())
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=SEED)
    oof = {name: np.zeros((len(train), 3)) for name in MODELS}
    if use_emb:
        e_tr, e_te = embed(train["review"], "emb_train.npy"), embed(test["review"], "emb_test.npy")
        oof["emb_lr"] = np.zeros((len(train), 3))

    # ---- out-of-fold scores: TF-IDF is fitted inside each fold (no leakage)
    for fold, (tr, va) in enumerate(skf.split(xt, y), 1):
        xtr, xva = tfidf_fit_transform(xt.iloc[tr], xt.iloc[va])
        for name, make in MODELS.items():
            oof[name][va] = scores(make().fit(xtr, y[tr]), xva)
        if use_emb:
            m = LogisticRegression(C=2, class_weight="balanced", max_iter=3000).fit(e_tr[tr], y[tr])
            oof["emb_lr"][va] = m.predict_proba(e_tr[va])
        print(f"fold {fold}/{k} done ({time.time() - t0:.0f}s)")

    res = {name: macro_f1(y, p) for name, p in oof.items()}
    for name, f in sorted(res.items(), key=lambda x: -x[1]):
        print(f"  {name:10s} CV macro F1 = {f:.4f}")

    # ---- candidates: best LR, best SVC, their average, + embeddings blend
    best_lr = max((n for n in res if n.startswith("lr")), key=res.get)
    best_svc = max((n for n in res if n.startswith("svc")), key=res.get)
    cands = {best_lr: [(best_lr, 1.0)], best_svc: [(best_svc, 1.0)],
             "ens_lr_svc": [(best_lr, 0.5), (best_svc, 0.5)]}
    if use_emb:
        for w in (0.2, 0.3, 0.4, 0.5):
            cands[f"ens+emb{w}"] = [(best_lr, (1 - w) / 2), (best_svc, (1 - w) / 2), ("emb_lr", w)]

    def blend(parts, src):
        return sum(w * src[n] for n, w in parts)

    cres = {c: macro_f1(y, blend(parts, oof)) for c, parts in cands.items()}
    for c, f in sorted(cres.items(), key=lambda x: -x[1]):
        print(f"  candidate {c:12s} CV macro F1 = {f:.4f}")
    best = max(cres, key=cres.get)
    p_oof = blend(cands[best], oof)

    # ---- bias for neutral / negative (prior adjustment), kept only if it helps
    grid = np.arange(-1.0, 2.01, 0.1)
    b_neg, b_neu, f_b = 0.0, 0.0, cres[best]
    for bn in grid:
        for bu in grid:
            f = macro_f1(y, with_bias(p_oof, bn, bu))
            if f > f_b + 0.002:
                b_neg, b_neu, f_b = bn, bu, f
    print(f"\nchosen: {best} | bias neg={b_neg:+.1f} neu={b_neu:+.1f} | CV macro F1 {cres[best]:.4f} -> {f_b:.4f}"
          + ("  (bias tuned on the same OOF scores: slightly optimistic)" if (b_neg, b_neu) != (0, 0) else ""))
    print(classification_report(y, LABELS[with_bias(p_oof, b_neg, b_neu).argmax(1)], labels=LABELS, digits=3, zero_division=0))

    # ---- refit on all training data and predict test
    xtr, xte = tfidf_fit_transform(xt, xs)
    test_scores = {}
    for name, _ in cands[best]:
        if name == "emb_lr":
            test_scores[name] = LogisticRegression(C=2, class_weight="balanced", max_iter=3000) \
                .fit(e_tr, y).predict_proba(e_te)
        else:
            test_scores[name] = scores(MODELS[name]().fit(xtr, y), xte)
    pred = LABELS[with_bias(blend(cands[best], test_scores), b_neg, b_neu).argmax(1)]

    # ---- step 5: write + validate submission
    sub = pd.DataFrame({"id": test["id"], "sentiment": pred})
    assert len(sub) == len(test) == 1069, f"expected 1069 rows, got {len(sub)}"
    assert (sub["id"].astype(str).values == test["id"].astype(str).values).all(), "ids differ from test.csv"
    assert sub["sentiment"].isin(LABELS).all(), "invalid labels"
    assert list(sub.columns) == ["id", "sentiment"]
    sub.to_csv("submission.csv", index=False)
    print("submission.csv written: 1069 rows, ids match test.csv, labels valid")
    print("predicted distribution:", sub["sentiment"].value_counts().to_dict())
    print(f"total time {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", action="store_true", help="add multilingual MiniLM embeddings")
    main(ap.parse_args().embeddings)

"""Optional local tag training. Supply your own compatible label data.
Run with uv run --extra classification python classify.py eval or apply.
"""

import collections
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_predict

import fontsim

TAGS = Path(__file__).with_name("data") / "gf_tags" / "families.csv"
EXTRA_INPUTS = ["pixel", "l_tail", "I_serif", "confusion", "stress"]
PCA_DIMS = 16  # per glyph
CLASSIFY_GLYPHS = "agRQe3&ykGM"
SCRIPT_TAGS = {"any": ["/Script/Formal", "/Script/Handwritten", "/Script/Informal"],  # not Upright Script: Kurale, Gabriela
               "handwritten": ["/Script/Handwritten"], "formal": ["/Script/Formal"]}
SCRIPT_STRONG = 50  # Google rates tags 0-100; below this a family only has a touch of it (Caudex)
DRAWING_GLYPHS = "agReyk"
SAME_DRAWING = 0.03  # mean glyph difference (0-1) under which two faces are the same drawing
SAME_WIDTH = 0.03  # glyph bitmaps fill their box, so narrow cuts need checking separately
MIN_CLASS = 12  # construction classes with fewer families are left out
# moods whose cross-validated Spearman ρ with Google's ratings is ≥ 0.55;
# Active, Excited, Happy, Innovative, Sophisticated don't reach it
MOODS = ["Artistic", "Awkward", "Business", "Calm", "Childlike", "Competent", "Cute", "Fancy",
         "Futuristic", "Loud", "Playful", "Rugged", "Sincere", "Stiff", "Vintage"]


def load_tags(path=TAGS):
    """{family lowercase: {tag: weight}}, preferring the default/400 instance of variable tags."""
    rows = collections.defaultdict(lambda: collections.defaultdict(dict))
    for fam, axes, tag, w in (r for r in csv.reader(open(path)) if len(r) >= 4):
        rows[fam.lower()][tag][axes] = float(w)
    out = {}
    for fam, tags in rows.items():
        out[fam] = {t: v.get("", v.get("wght@400", np.mean(list(v.values())))) for t, v in tags.items()}
    return out


def construction(tags):
    """The family's strongest construction tag, e.g. 'sans/humanist', or None."""
    c = {t: w for t, w in tags.items() if t.split("/")[1] in ("Sans", "Serif", "Slab")}
    if not c:
        return None
    t = max(c, key=c.get)
    return t.strip("/").lower().replace(" ", "_")


def representative(faces):
    """The face a family's tags describe best: upright, weight class nearest 400."""
    up = [f for f in faces if not f["italic"]] or faces
    return min(up, key=lambda f: (abs((f["weight_class"] or 400) - 400), len(f["name"])))


def inputs(db, fonts):
    """Feature matrix for all faces: measured features + per-glyph PCA of bitmaps."""
    keys = fontsim.FEATURES + EXTRA_INPUTS
    X = np.array([[f["features"].get(k, np.nan) for k in keys] for f in fonts], dtype=np.float32)
    pos = {f["id"]: i for i, f in enumerate(fonts)}
    blocks, names = [X], list(keys)
    rng = np.random.default_rng(0)
    for g in CLASSIFY_GLYPHS:
        ids, M, _ = fontsim.glyph_matrix(db, g)
        rows = np.array([pos.get(i, -1) for i in ids])
        sample = rng.choice(len(M), min(6000, len(M)), replace=False)
        pca = PCA(PCA_DIMS, random_state=0).fit(M[sample].astype(np.float32) / 255)
        Z = np.full((len(fonts), PCA_DIMS), np.nan, np.float32)
        ok = rows >= 0
        for s in range(0, len(M), 8192):  # chunked: the float copy of M is large
            part = slice(s, s + 8192)
            Z[rows[part][ok[part]]] = pca.transform(M[part][ok[part]].astype(np.float32) / 255)
        blocks.append(Z)
        names += [f"{g}_pc{i}" for i in range(PCA_DIMS)]
        fontsim._GLYPH_CACHE.clear()  # one glyph's matrix at a time
    return np.hstack(blocks), names


def training_set(fonts, tags):
    """Indices of one representative face per tagged family, and that family's tags."""
    by_fam = collections.defaultdict(list)
    for i, f in enumerate(fonts):
        if f["family"].lower() in tags:
            by_fam[f["family"].lower()].append((i, f))
    idx, labels = [], []
    for fam, members in by_fam.items():
        rep = representative([f for _, f in members])
        idx.append(next(i for i, f in members if f is rep))
        labels.append(tags[fam])
    return np.array(idx), labels


def targets(labels):
    """construction labels (None = untagged), and {tag: weights with NaN = unrated}."""
    cons = [construction(t) for t in labels]
    counts = collections.Counter(c for c in cons if c)
    cons = [c if c and counts[c] >= MIN_CLASS else None for c in cons]
    reg = {}
    for group in ("Expressive", "Quality"):
        for tag in sorted({t for l in labels for t in l if t.split("/")[1] == group}):
            reg[tag] = np.array([l.get(tag, np.nan) for l in labels], dtype=float)
    return cons, reg


def script_labels(labels, kind):
    return np.array([any(l.get(t, 0) >= SCRIPT_STRONG for t in SCRIPT_TAGS[kind]) for l in labels])


def italic_examples(fonts, idx):
    """For each representative in idx, an italic face of its family, or -1.

    Script training sees these with the family's label, so that ordinary italics
    count as not script instead of looking like the slanted faces it was taught.
    """
    by_fam = collections.defaultdict(list)
    for i, f in enumerate(fonts):
        if f["italic"]:
            by_fam[f["family"].lower()].append((i, f))
    out = []
    for i in idx:
        members = by_fam.get(fonts[i]["family"].lower())
        if not members or fonts[i]["italic"]:
            out.append(-1)
            continue
        rep = representative([f for _, f in members])
        out.append(next(j for j, f in members if f is rep))
    return np.array(out)


def drawing_groups(db, fonts):
    """{font id: group} for faces that are the same drawing under different family
    names: script and language versions (Noto Sans Hebrew, Diodrum Cyrillic).

    Only faces sharing a name's first word and a slant are compared, so distinct
    families whose letters happen to be close stay apart. Faces alone in their group are left out.
    """
    glyphs = {}
    for g in DRAWING_GLYPHS:
        ids, M, _ = fontsim.glyph_matrix(db, g)
        glyphs[g] = (dict(zip(ids.tolist(), range(len(ids)))), M)
        fontsim._GLYPH_CACHE.clear()

    def vec(f):
        parts = [M[pos[f["id"]]] if f["id"] in pos else None for pos, M in glyphs.values()]
        return None if any(p is None for p in parts) else np.concatenate(parts).astype(np.float32) / 255

    by_word = collections.defaultdict(list)
    for f in fonts:
        by_word[(re.split(r"[\s_]+", f["family"].strip().lower())[0], f["italic"])].append(f)
    out, next_group = {}, 0
    for faces in by_word.values():
        if len({f["family"] for f in faces}) < 2:
            continue
        leaders, members = [], []
        for f in faces:
            v = vec(f)
            if v is None:
                continue
            w = f["features"].get("width_n", np.nan)
            for j, (lv, lw) in enumerate(leaders):
                if np.abs(v - lv).mean() < SAME_DRAWING and not abs(w - lw) > SAME_WIDTH * lw:
                    members[j].append(f)
                    break
            else:
                leaders.append((v, w))
                members.append([f])
        for group in members:
            if len({f["family"] for f in group}) > 1:
                out.update((f["id"], next_group) for f in group)
                next_group += 1
    return out


def classifier():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                          l2_regularization=1.0, class_weight="balanced", random_state=0)


def regressor():
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                         l2_regularization=1.0, random_state=0)


def cmd_eval(db, fonts, tags):
    X, names = inputs(db, fonts)
    idx, labels = training_set(fonts, tags)
    cons, reg = targets(labels)
    print(f"{len(idx)} tagged families in the library; inputs: {X.shape[1]} columns")

    has = np.array([c is not None for c in cons])
    y = np.array([c for c in cons if c])
    for label, cols in (("features only", slice(0, len(fontsim.FEATURES) + len(EXTRA_INPUTS))),
                        ("features + glyph shapes", slice(None))):
        Xc = X[idx[has]][:, cols]
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        proba = cross_val_predict(classifier(), Xc, y, cv=cv, method="predict_proba")
        classes = np.unique(y)
        pred = classes[proba.argmax(1)]
        top2 = np.array([t in classes[np.argsort(-p)[:2]] for t, p in zip(y, proba)])
        coarse = np.mean([a.split("/")[0] == b.split("/")[0] for a, b in zip(pred, y)])
        print(f"\nconstruction, {label}: accuracy {np.mean(pred == y):.2f}, top-2 {top2.mean():.2f}, "
              f"sans/serif/slab {coarse:.2f} ({len(y)} families, {len(classes)} classes)")
    print("  per class (recall, n):")
    for c in classes:
        m = y == c
        print(f"    {c:28s} {np.mean(pred[m] == c):.2f}  {m.sum()}")

    print("\nscript (one prediction per kind):")
    ital = italic_examples(fonts, idx)
    for kind in SCRIPT_TAGS:
        y = script_labels(labels, kind)
        p = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(idx, y):
            t = tr[ital[tr] >= 0]
            p[te] = classifier().fit(X[np.r_[idx[tr], ital[t]]], np.r_[y[tr], y[t]]).predict_proba(X[idx[te]])[:, 1]
        hit = p >= fontsim.SCRIPT_MIN
        print(f"  {kind:12s} average precision {average_precision_score(y, p):.2f}, at {fontsim.SCRIPT_MIN}: "
              f"precision {y[hit].mean():.2f}, recall {hit[y].mean():.2f}  ({y.sum()} of {len(y)} families)")

    print("\nmood and quality (Spearman ρ between predicted and Google's rating, cross-validated):")
    for tag, w in reg.items():
        ok = np.isfinite(w)
        if ok.sum() < 60:
            continue
        p = cross_val_predict(regressor(), X[idx[ok]], w[ok], cv=KFold(5, shuffle=True, random_state=0))
        print(f"  {tag:28s} ρ {spearmanr(p, w[ok]).statistic:5.2f}  (n={ok.sum()})")


def cmd_apply(db, fonts, tags):
    """Train on every tagged family and store tags for every face in `predicted`.

    construction: {class: probability}; mood: {mood: 0-100}; script: {kind: probability};
    drawing: group shared by faces with the same letters (see drawing_groups). Families Google
    has tagged keep Google's own values (source "google"), the rest are
    predictions (source "model").
    """
    X, _ = inputs(db, fonts)
    idx, labels = training_set(fonts, tags)
    cons, reg = targets(labels)
    has = np.array([c is not None for c in cons])
    clf = classifier().fit(X[idx[has]], np.array([c for c in cons if c]))
    proba = clf.predict_proba(X)
    moods = {}
    for m in MOODS:
        w = reg[f"/Expressive/{m}"]
        ok = np.isfinite(w)
        moods[m.lower()] = np.clip(regressor().fit(X[idx[ok]], w[ok]).predict(X), 0, 100)
    ital = italic_examples(fonts, idx)
    extra = ital >= 0
    fams = np.array([f["family"].lower() for f in fonts])
    script, held_out, is_script = {}, {}, {}
    for k in SCRIPT_TAGS:
        y = script_labels(labels, k)
        script[k] = classifier().fit(X[np.r_[idx, ital[extra]]], np.r_[y, y[extra]]).predict_proba(X)[:, 1]
        # for tagged families the model's view from when it hadn't seen them, to rank them by
        held_out[k] = script[k].copy()
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(idx, y):
            t = tr[extra[tr]]
            m = np.isin(fams, fams[idx[te]])
            held_out[k][m] = classifier().fit(X[np.r_[idx[tr], ital[t]]], np.r_[y[tr], y[t]]).predict_proba(X[m])[:, 1]
        is_script[k] = dict(zip(fams[idx], y))
    drawings = drawing_groups(db, fonts)

    db.execute("create table if not exists predicted (font_id int primary key, tags text)")
    db.execute("delete from predicted")
    rows = []
    for i, f in enumerate(fonts):
        truth = tags.get(f["family"].lower())
        c = construction(truth) if truth else None
        if c in clf.classes_:
            cons_i, src = {c: 1.0}, "google"
        else:
            cons_i, src = {k: round(float(p), 3) for k, p in zip(clf.classes_, proba[i]) if p >= 0.05}, "model"
        mood_i = {m: round(float(v[i])) for m, v in moods.items()}
        if truth:  # Google's own ratings where it rated this mood
            mood_i.update({m.lower(): round(truth[f"/Expressive/{m}"]) for m in MOODS
                           if f"/Expressive/{m}" in truth})
        script_i = {k: round(float(p[i]), 3) for k, p in script.items()}
        if truth:  # Google decides yes or no; the held-out score only orders the faces within that
            script_i = {k: round(float(max(fontsim.SCRIPT_MIN, held_out[k][i]) if is_script[k][fams[i]]
                                       else min(fontsim.SCRIPT_MIN - 0.01, held_out[k][i])), 3) for k in script}
        rows.append((f["id"], json.dumps({"construction": cons_i, "mood": mood_i, "script": script_i, "source": src,
                                          **({"drawing": drawings[f["id"]]} if f["id"] in drawings else {})})))
    db.executemany("insert into predicted values (?, ?)", rows)
    db.commit()
    n_google = sum('"source": "google"' in r[1] for r in rows)
    print(f"tags stored for {len(rows)} faces ({n_google} from Google's own tags, the rest predicted)")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in {"eval","apply"}:
        sys.exit("Choose eval or apply.")
    if not TAGS.is_file():
        sys.exit("This optional step needs local labels in data/gf_tags/families.csv.")
    with fontsim.connect() as db:
        {"eval":cmd_eval,"apply":cmd_apply}[sys.argv[1]](db,fontsim.load_library(db),load_tags())

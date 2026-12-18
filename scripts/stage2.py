#!/usr/bin/env python3
"""Stage 2: Pawpularity flag model, description text features, honest holdout
threshold validation, ONNX conversion measurement.

Data: data/train.csv (adoption, 14,993), data/pawpularity_train.csv (9,912).
Outputs: stage2_results.json, models/*.onnx
Run: ~/.cache/pf-venv/bin/python stage2.py
Deps: pandas, numpy, scikit-learn, lightgbm, onnx, onnxruntime, onnxmltools
"""
import hashlib, json, re, time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import (accuracy_score, cohen_kappa_score,
                             mean_absolute_error, mean_squared_error, r2_score)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"; MODELS.mkdir(exist_ok=True)
RNG = 42
R = {}

def sha256(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

# ============================================================ 1. Pawpularity
paw = pd.read_csv(DATA / "pawpularity_train.csv")
FLAGS = ["Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory",
         "Group", "Collage", "Human", "Occlusion", "Info", "Blur"]
R["pawpularity_data"] = {
    "rows": int(len(paw)), "bytes": int((DATA / "pawpularity_train.csv").stat().st_size),
    "sha256": sha256(DATA / "pawpularity_train.csv"),
    "source": "https://raw.githubusercontent.com/davidbroberts/pawpularity/HEAD/data/train.csv",
    "cross_check": "audreyzinn17/BigDataFinal train.csv SHA-256 identical",
    "score_describe": paw["Pawpularity"].describe().round(2).to_dict(),
    "dup_ids": int(paw["Id"].duplicated().sum()),
}
flag_stats = {}
for f in FLAGS:
    g = paw.groupby(f)["Pawpularity"]
    flag_stats[f] = {
        "prevalence_pct": round(float(paw[f].mean() * 100), 1),
        "mean_when_1": round(float(g.mean().get(1, np.nan)), 2),
        "mean_when_0": round(float(g.mean().get(0, np.nan)), 2),
        "diff": round(float(g.mean().get(1, 0) - g.mean().get(0, 0)), 2),
        "corr": round(float(paw[f].corr(paw["Pawpularity"])), 3),
    }
R["paw_flag_stats"] = flag_stats
paw["n_positive_flags"] = paw[["Subject Focus", "Eyes", "Face", "Near"]].sum(axis=1)
R["paw_positive_flag_count"] = paw.groupby("n_positive_flags")["Pawpularity"].agg(
    ["size", "mean"]).round(2).reset_index().to_dict("records")

Xp, yp = paw[FLAGS].astype(float), paw["Pawpularity"].astype(float)
kf = KFold(5, shuffle=True, random_state=RNG)
def cv_reg(make_model, X, y):
    oof = np.zeros(len(y))
    for tr, va in kf.split(X):
        m = make_model(); m.fit(X.iloc[tr] if hasattr(X, "iloc") else X[tr],
                                y.iloc[tr] if hasattr(y, "iloc") else y[tr])
        oof[va] = m.predict(X.iloc[va] if hasattr(X, "iloc") else X[va])
    return oof

oof_mean = np.full(len(yp), yp.mean())
oof_ridge = cv_reg(lambda: Ridge(alpha=1.0), Xp, yp)
lgb_paw_params = dict(objective="regression", learning_rate=0.05, num_leaves=31,
                      min_data_in_leaf=40, feature_fraction=0.9, bagging_fraction=0.9,
                      bagging_freq=1, lambda_l2=5.0, seed=RNG, verbose=-1, num_threads=4)
oof_lgb = np.zeros(len(yp)); imp = np.zeros(len(FLAGS))
for tr, va in kf.split(Xp):
    m = lgb.train(lgb_paw_params, lgb.Dataset(Xp.iloc[tr], yp.iloc[tr]), num_boost_round=500)
    oof_lgb[va] = m.predict(Xp.iloc[va]); imp += m.feature_importance(importance_type="gain")
def reg_metrics(oof):
    return {"rmse": round(float(np.sqrt(mean_squared_error(yp, oof))), 3),
            "mae": round(float(mean_absolute_error(yp, oof)), 3),
            "r2": round(float(r2_score(yp, oof)), 4)}
R["paw_models_cv"] = {"mean_baseline": reg_metrics(oof_mean),
                      "ridge_flags": reg_metrics(oof_ridge),
                      "lightgbm_flags": reg_metrics(oof_lgb)}
ridge_full = Ridge(alpha=1.0).fit(Xp, yp)
R["paw_ridge_coef"] = {f: round(float(c), 2) for f, c in zip(FLAGS, ridge_full.coef_)}
R["paw_lgb_importance_gain_pct"] = {f: round(float(v / imp.sum() * 100), 1)
                                    for f, v in zip(FLAGS, imp)}
# counterfactual: flip each flag on full-data LightGBM, mean predicted change
paw_full = lgb.train(lgb_paw_params, lgb.Dataset(Xp, yp), num_boost_round=500)
base_pred = paw_full.predict(Xp)
cf = {}
for f in FLAGS:
    X2 = Xp.copy(); X2[f] = 1
    cf[f"set_{f}_to_1"] = {"n_changed": int((Xp[f] == 0).sum()),
                           "mean_pred_change_on_changed": round(
                               float((paw_full.predict(X2) - base_pred)[Xp[f] == 0].mean()), 2)}
    X2 = Xp.copy(); X2[f] = 0
    cf[f"set_{f}_to_0"] = {"n_changed": int((Xp[f] == 1).sum()),
                           "mean_pred_change_on_changed": round(
                               float((paw_full.predict(X2) - base_pred)[Xp[f] == 1].mean()), 2)}
R["paw_counterfactual"] = cf
print("Pawpularity models:", R["paw_models_cv"])
print("Flag diffs:", {f: flag_stats[f]["diff"] for f in FLAGS})

# ============================================================ 2. Adoption + text
df = pd.read_csv(DATA / "train.csv")

def add_base_features(d):
    d = d.copy()
    desc = d["Description"].fillna("")
    d["desc_chars"] = desc.str.len()
    d["desc_words"] = desc.str.split().str.len().fillna(0).astype(int)
    d["has_desc"] = (d["desc_chars"] > 0).astype(int)
    name = d["Name"].fillna("")
    d["has_name"] = ((name.str.strip() != "") & (name.str.lower() != "no name")).astype(int)
    d["name_len"] = name.str.len()
    d["num_colors"] = ((d[["Color1", "Color2", "Color3"]] != 0).sum(axis=1)).astype(int)
    d["is_mixed_breed"] = ((d["Breed1"] == 307) | (d["Breed2"] == 307)).astype(int)
    d["has_breed2"] = (d["Breed2"] != 0).astype(int)
    d["fee_is_zero"] = (d["Fee"] == 0).astype(int)
    d["fee_log1p"] = np.log1p(d["Fee"].clip(lower=0))
    d["age_log1p"] = np.log1p(d["Age"].clip(lower=0))
    d["care_yes_count"] = ((d[["Vaccinated", "Dewormed", "Sterilized"]] == 1).sum(axis=1)).astype(int)
    d["has_photo"] = (d["PhotoAmt"] > 0).astype(int)
    d["has_video"] = (d["VideoAmt"] > 0).astype(int)
    return d

KEYWORD_GROUPS = {
    "kw_personality_pos": r"\b(friendly|playful|gentle|loving|sweet|affectionate|calm|active|smart|intelligent|obedient|loyal|cheerful|happy|adorable|cute|lovely|kind|quiet|independent|cuddly|energetic|curious|brave|good natured|well behaved)\b",
    "kw_health_care": r"\b(vaccinated|dewormed|sterilised|sterilized|neutered|spayed|healthy|vet|vaccination|medical|treated|recovered)\b",
    "kw_training": r"\b(litter trained|potty trained|toilet trained|house trained|trained|leash|commands|obedience)\b",
    "kw_social": r"\b(good with|gets along|children|kids|other cats|other dogs|family|companion|playmate)\b",
    "kw_urgency_negative": r"\b(urgent|rescued|rescue|abandoned|stray|injured|sick|dumped|orphan|starving|hurt|wound|disease|blind|disabled)\b",
    "kw_cta_contact": r"\b(contact|whatsapp|call|pm me|message|adopt|adoption|interested|please)\b",
    "kw_food_living": r"\b(eats|food|kibbles|indoor|outdoor|apartment|house|garden|litter box)\b",
    "kw_age_story": r"\b(months old|years old|weeks old|born|kitten|puppy|adult|senior|young)\b",
}

def add_text_features(d):
    d = d.copy()
    desc = d["Description"].fillna("")
    low = desc.str.lower()
    for name, pat in KEYWORD_GROUPS.items():
        cnt = low.str.count(pat)
        d[name] = cnt.astype(int)
        d[name + "_has"] = (cnt > 0).astype(int)
    words = desc.str.split()
    d["desc_sentences"] = desc.str.count(r"[.!?]+").astype(int)
    d["desc_exclaim"] = desc.str.count("!").astype(int)
    d["desc_question"] = desc.str.count(r"\?").astype(int)
    d["desc_caps_ratio"] = desc.apply(
        lambda s: (sum(c.isupper() for c in s) / max(len(s), 1)))
    d["desc_digit"] = desc.str.contains(r"\d").astype(int)
    d["desc_nonalpha_ratio"] = desc.apply(
        lambda s: (sum(not c.isalnum() and not c.isspace() for c in s) / max(len(s), 1)))
    d["desc_unique_ratio"] = words.apply(
        lambda w: len(set(x.lower() for x in w)) / max(len(w), 1) if isinstance(w, list) else 0)
    d["desc_avg_word_len"] = words.apply(
        lambda w: np.mean([len(x) for x in w]) if isinstance(w, list) and w else 0)
    d["desc_len_50_150"] = ((d["desc_words"] >= 50) & (d["desc_words"] <= 150)).astype(int)
    d["desc_len_over_200"] = (d["desc_words"] > 200).astype(int)
    d["kw_groups_present"] = d[[k + "_has" for k in KEYWORD_GROUPS]].sum(axis=1)
    return d

df = add_text_features(add_base_features(df))
y = df["AdoptionSpeed"].astype(int)

# keyword group stats vs speed
kw_stats = {}
for name in KEYWORD_GROUPS:
    h = df[name + "_has"] == 1
    kw_stats[name] = {"prevalence_pct": round(float(h.mean() * 100), 1),
                      "mean_speed_has": round(float(df.loc[h, "AdoptionSpeed"].mean()), 3),
                      "mean_speed_not": round(float(df.loc[~h, "AdoptionSpeed"].mean()), 3),
                      "pct_never4_has": round(float((df.loc[h, "AdoptionSpeed"] == 4).mean() * 100), 1),
                      "pct_never4_not": round(float((df.loc[~h, "AdoptionSpeed"] == 4).mean() * 100), 1)}
R["keyword_group_stats"] = kw_stats
print("Keyword stats:", json.dumps(kw_stats, indent=1))

BASE_FEATURES = ["Type", "Age", "age_log1p", "Breed1", "Breed2", "Gender", "Color1", "Color2",
                 "Color3", "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized",
                 "Health", "Quantity", "Fee", "fee_log1p", "fee_is_zero", "State", "VideoAmt",
                 "PhotoAmt", "has_photo", "has_video", "desc_chars", "desc_words", "has_desc",
                 "has_name", "name_len", "num_colors", "is_mixed_breed", "has_breed2", "care_yes_count"]
TEXT_FEATURES = [c for c in df.columns if c.startswith("kw_") or c.startswith("desc_")
                 and c not in ("desc_chars", "desc_words")]
TEXT_FEATURES = sorted(set(TEXT_FEATURES) - {"desc_chars", "desc_words"})
CATS = ["Type", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
        "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health", "State"]
params = dict(objective="regression", metric="rmse", learning_rate=0.05, num_leaves=63,
              min_data_in_leaf=40, feature_fraction=0.85, bagging_fraction=0.85, bagging_freq=1,
              lambda_l2=5.0, seed=RNG, verbose=-1, num_threads=4)

def qwk(y_true, y_pred):
    return float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))

def tune_thresholds(y_true, pred):
    """Coordinate search over 4 thresholds maximising QWK (fast confusion)."""
    yv = np.asarray(y_true); W = (np.subtract.outer(range(5), range(5)) ** 2) / 16.0
    def q(th):
        p = np.digitize(pred, th)
        O = np.zeros((5, 5)); np.add.at(O, (yv, p), 1)
        E = np.outer(O.sum(1), O.sum(0)) / O.sum()
        return 1 - (W * O).sum() / (W * E).sum()
    th = np.array([0.5, 1.5, 2.5, 3.5]); best = q(th)
    for step in (0.2, 0.1, 0.05, 0.02):
        improved = True
        while improved:
            improved = False
            for i in range(4):
                for delta in (-step, step):
                    cand = th.copy(); cand[i] += delta
                    if np.all(np.diff(cand) > 0.01) and q(cand) > best + 1e-9:
                        th, best, improved = cand, q(cand), True
    return [round(float(t), 3) for t in th], float(best)

def cv_adoption(features, use_svd=False, rounds=800):
    skf = StratifiedKFold(5, shuffle=True, random_state=RNG)
    oof = np.zeros(len(df)); imp = np.zeros(len(features) + (32 if use_svd else 0))
    for tr, va in skf.split(df, y):
        Xtr = df[features].iloc[tr].copy(); Xva = df[features].iloc[va].copy()
        for c in CATS:
            if c in Xtr: Xtr[c] = Xtr[c].astype("category"); Xva[c] = Xva[c].astype("category")
        if use_svd:
            vec = TfidfVectorizer(lowercase=True, min_df=20, max_features=3000,
                                  ngram_range=(1, 2), sublinear_tf=True)
            Ttr = vec.fit_transform(df["Description"].fillna("").iloc[tr])
            Tva = vec.transform(df["Description"].fillna("").iloc[va])
            svd = TruncatedSVD(32, random_state=RNG)
            Str, Sva = svd.fit_transform(Ttr), svd.transform(Tva)
            for i in range(32):
                Xtr[f"svd{i}"] = Str[:, i]; Xva[f"svd{i}"] = Sva[:, i]
        m = lgb.train(params, lgb.Dataset(Xtr, y.iloc[tr]), num_boost_round=rounds)
        oof[va] = m.predict(Xva)
        imp += m.feature_importance(importance_type="gain")
    pred_round = np.clip(np.round(oof), 0, 4).astype(int)
    th, q_tuned = tune_thresholds(y, oof)
    names = features + ([f"svd{i}" for i in range(32)] if use_svd else [])
    return oof, {
        "qwk_round": round(qwk(y, pred_round), 4),
        "qwk_oof_threshold_tuned_optimistic": round(q_tuned, 4),
        "oof_thresholds": th,
        "mae_round": round(float(mean_absolute_error(y, pred_round)), 4),
        "mae_continuous": round(float(mean_absolute_error(y, oof)), 4),
        "accuracy_round": round(float(accuracy_score(y, pred_round)), 4),
        "importance_gain_pct_top20": {n: round(float(v / imp.sum() * 100), 1)
                                      for n, v in sorted(zip(names, imp),
                                                         key=lambda t: -t[1])[:20]},
    }

oof_base, R["adoption_base"] = cv_adoption(BASE_FEATURES)
print("base:", R["adoption_base"]["qwk_round"], R["adoption_base"]["qwk_oof_threshold_tuned_optimistic"])
oof_kw, R["adoption_base_plus_keyword"] = cv_adoption(BASE_FEATURES + TEXT_FEATURES)
print("+keyword:", R["adoption_base_plus_keyword"]["qwk_round"],
      R["adoption_base_plus_keyword"]["qwk_oof_threshold_tuned_optimistic"])
oof_svd, R["adoption_base_plus_keyword_plus_tfidf_svd32"] = cv_adoption(
    BASE_FEATURES + TEXT_FEATURES, use_svd=True)
print("+keyword+svd:", R["adoption_base_plus_keyword_plus_tfidf_svd32"]["qwk_round"],
      R["adoption_base_plus_keyword_plus_tfidf_svd32"]["qwk_oof_threshold_tuned_optimistic"])
R["text_features"] = TEXT_FEATURES

# ============================================================ 3. Honest holdout
# Repeat 5 stratified 80/20 splits. Thresholds tuned ONLY on inner OOF of the
# train part; holdout evaluated untouched. Also tune on holdout itself to
# quantify the optimistic bias of same-set threshold tuning.
FEATS = BASE_FEATURES + TEXT_FEATURES
def prep(idx):
    X = df[FEATS].iloc[idx].copy()
    for c in CATS: X[c] = X[c].astype("category")
    return X

holdout_runs = []
for seed in (42, 1, 7, 123, 2026):
    tr_idx, ho_idx = train_test_split(np.arange(len(df)), test_size=0.2,
                                      stratify=y, random_state=seed)
    # inner OOF on train part for threshold tuning
    inner = StratifiedKFold(5, shuffle=True, random_state=seed)
    oof_in = np.zeros(len(tr_idx))
    ytr = y.iloc[tr_idx].reset_index(drop=True)
    for itr, iva in inner.split(tr_idx, ytr):
        m = lgb.train(params, lgb.Dataset(prep(tr_idx[itr]), y.iloc[tr_idx[itr]]),
                      num_boost_round=800)
        oof_in[iva] = m.predict(prep(tr_idx[iva]))
    th_inner, q_inner_tuned = tune_thresholds(ytr, oof_in)
    q_inner_round = qwk(ytr, np.clip(np.round(oof_in), 0, 4).astype(int))
    # final model on all train part -> holdout
    m = lgb.train(params, lgb.Dataset(prep(tr_idx), y.iloc[tr_idx]), num_boost_round=800)
    pred_ho = m.predict(prep(ho_idx)); yho = y.iloc[ho_idx]
    th_ho, q_ho_self_tuned = tune_thresholds(yho, pred_ho)
    holdout_runs.append({
        "seed": seed,
        "inner_oof_qwk_round": round(q_inner_round, 4),
        "inner_oof_qwk_threshold_tuned_on_inner": round(q_inner_tuned, 4),
        "thresholds_from_inner": th_inner,
        "holdout_qwk_round": round(qwk(yho, np.clip(np.round(pred_ho), 0, 4).astype(int)), 4),
        "holdout_qwk_inner_thresholds": round(qwk(yho, np.digitize(pred_ho, th_inner)), 4),
        "holdout_qwk_self_tuned_optimistic": round(q_ho_self_tuned, 4),
        "holdout_mae_continuous": round(float(mean_absolute_error(yho, pred_ho)), 4),
    })
    print("holdout", holdout_runs[-1])
agg = {}
for k in holdout_runs[0]:
    if k != "seed" and isinstance(holdout_runs[0][k], (int, float)):
        vals = [r[k] for r in holdout_runs]
        agg[k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}
R["holdout_honest"] = {"runs": holdout_runs, "aggregate": agg,
                       "method": "5x stratified 80/20; thresholds tuned on inner 5-fold OOF of train part only"}

# ============================================================ 4. ONNX
from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType
import onnxruntime as ort

def train_numeric(features, num_leaves=63, rounds=800):
    p = dict(params, num_leaves=num_leaves)
    X = df[features].astype(float)
    return lgb.train(p, lgb.Dataset(X, y), num_boost_round=rounds), X

def export_measure(model, X, name):
    onx = convert_lightgbm(model, initial_types=[("input", FloatTensorType([None, X.shape[1]]))],
                           target_opset=12, zipmap=False)
    path = MODELS / name
    with open(path, "wb") as f: f.write(onx.SerializeToString())
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    sample = X.iloc[:2000].to_numpy(dtype=np.float32)
    out = sess.run(None, {"input": sample})[0].ravel()
    ref = model.predict(X.iloc[:2000])
    # latency: single row and batch 1000, warmed
    one = sample[:1]
    for _ in range(20): sess.run(None, {"input": one})
    t0 = time.perf_counter()
    for _ in range(500): sess.run(None, {"input": one})
    single_ms = (time.perf_counter() - t0) / 500 * 1000
    batch = sample[:1000]
    t0 = time.perf_counter()
    for _ in range(50): sess.run(None, {"input": batch})
    batch_ms = (time.perf_counter() - t0) / 50 * 1000
    return {"file": f"models/{name}", "bytes": int(path.stat().st_size),
            "kb": round(path.stat().st_size / 1024, 1),
            "n_features": int(X.shape[1]), "n_trees": int(model.num_trees()),
            "parity_max_abs_diff_vs_lightgbm": float(np.max(np.abs(out - ref))),
            "onnxruntime_single_row_ms": round(single_ms, 3),
            "onnxruntime_batch1000_ms": round(batch_ms, 2)}

onnx_res = {}
m_full, X_full = train_numeric(FEATS, 63, 800)
onnx_res["adoption_base_keyword_63leaves_800rounds"] = export_measure(
    m_full, X_full, "adoption_speed.onnx")
m_small, _ = train_numeric(FEATS, 31, 300)
onnx_res["adoption_base_keyword_31leaves_300rounds"] = export_measure(
    m_small, X_full, "adoption_speed_small.onnx")
# CV check: numeric-coded (no native categorical) vs categorical, same folds
oof_num, num_res = cv_adoption.__wrapped__(FEATS) if hasattr(cv_adoption, "__wrapped__") else (None, None)
# simpler: quick numeric CV inline
skf = StratifiedKFold(5, shuffle=True, random_state=RNG)
oof_n = np.zeros(len(df))
Xn = df[FEATS].astype(float)
for tr, va in skf.split(Xn, y):
    mm = lgb.train(params, lgb.Dataset(Xn.iloc[tr], y.iloc[tr]), num_boost_round=800)
    oof_n[va] = mm.predict(Xn.iloc[va])
R["adoption_numeric_coded_cv"] = {
    "qwk_round": round(qwk(y, np.clip(np.round(oof_n), 0, 4).astype(int)), 4),
    "note": "categorical codes as plain numbers (ONNX-friendly); compare adoption_base_plus_keyword"}
# pawpularity ONNX
onx = convert_lightgbm(paw_full, initial_types=[("input", FloatTensorType([None, len(FLAGS)]))],
                       target_opset=12, zipmap=False)
ppath = MODELS / "pawpularity_flags.onnx"
with open(ppath, "wb") as f: f.write(onx.SerializeToString())
sess = ort.InferenceSession(str(ppath), providers=["CPUExecutionProvider"])
sample = Xp.iloc[:1000].to_numpy(dtype=np.float32)
out = sess.run(None, {"input": sample})[0].ravel()
onnx_res["pawpularity_flags"] = {
    "file": "models/pawpularity_flags.onnx", "bytes": int(ppath.stat().st_size),
    "kb": round(ppath.stat().st_size / 1024, 1), "n_features": len(FLAGS),
    "n_trees": int(paw_full.num_trees()),
    "parity_max_abs_diff_vs_lightgbm": float(np.max(np.abs(out - paw_full.predict(Xp.iloc[:1000]))))}
R["onnx"] = onnx_res
print("ONNX:", json.dumps(onnx_res, indent=1))
print("numeric-coded CV QWK:", R["adoption_numeric_coded_cv"])

with open(ROOT / "stage2_results.json", "w") as f:
    json.dump(R, f, indent=1, ensure_ascii=False, default=str)
print("saved stage2_results.json")

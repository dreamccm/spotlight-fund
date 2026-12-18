#!/usr/bin/env python3
"""Stage 3: breed/categorical target encoding to recover numeric-coding loss,
final model selection, ONNX export for web MVP, honest holdout update.

Outputs: stage3_results.json, models/adoption_speed_stage3.onnx,
         web/model.onnx, web/model_meta.json
Run: ~/.cache/pf-venv/bin/python stage3.py
"""
import gzip, json, re, time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, mean_absolute_error
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parent
DATA, MODELS, WEB = ROOT / "data", ROOT / "models", ROOT / "web"
MODELS.mkdir(exist_ok=True); WEB.mkdir(exist_ok=True)
RNG = 42
R = {}

# ---------- feature engineering (identical to stage2.py) ----------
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
    d["desc_caps_ratio"] = desc.apply(lambda s: sum(c.isupper() for c in s) / max(len(s), 1))
    d["desc_digit"] = desc.str.contains(r"\d").astype(int)
    d["desc_nonalpha_ratio"] = desc.apply(
        lambda s: sum(not c.isalnum() and not c.isspace() for c in s) / max(len(s), 1))
    d["desc_unique_ratio"] = words.apply(
        lambda w: len(set(x.lower() for x in w)) / max(len(w), 1) if isinstance(w, list) else 0)
    d["desc_avg_word_len"] = words.apply(
        lambda w: np.mean([len(x) for x in w]) if isinstance(w, list) and w else 0)
    d["desc_len_50_150"] = ((d["desc_words"] >= 50) & (d["desc_words"] <= 150)).astype(int)
    d["desc_len_over_200"] = (d["desc_words"] > 200).astype(int)
    d["kw_groups_present"] = d[[k + "_has" for k in KEYWORD_GROUPS]].sum(axis=1)
    return d

df = add_text_features(add_base_features(pd.read_csv(DATA / "train.csv")))
y = df["AdoptionSpeed"].astype(int).to_numpy()
BASE = ["Type", "Age", "age_log1p", "Breed1", "Breed2", "Gender", "Color1", "Color2",
        "Color3", "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized",
        "Health", "Quantity", "Fee", "fee_log1p", "fee_is_zero", "State", "VideoAmt",
        "PhotoAmt", "has_photo", "has_video", "desc_chars", "desc_words", "has_desc",
        "has_name", "name_len", "num_colors", "is_mixed_breed", "has_breed2", "care_yes_count"]
TEXT = ['desc_avg_word_len', 'desc_caps_ratio', 'desc_digit', 'desc_exclaim', 'desc_len_50_150',
        'desc_len_over_200', 'desc_nonalpha_ratio', 'desc_question', 'desc_sentences',
        'desc_unique_ratio', 'kw_age_story', 'kw_age_story_has', 'kw_cta_contact',
        'kw_cta_contact_has', 'kw_food_living', 'kw_food_living_has', 'kw_groups_present',
        'kw_health_care', 'kw_health_care_has', 'kw_personality_pos', 'kw_personality_pos_has',
        'kw_social', 'kw_social_has', 'kw_training', 'kw_training_has', 'kw_urgency_negative',
        'kw_urgency_negative_has']
FEATS = BASE + TEXT
PARAMS = dict(objective="regression", metric="rmse", learning_rate=0.05, num_leaves=63,
              min_data_in_leaf=40, feature_fraction=0.85, bagging_fraction=0.85,
              bagging_freq=1, lambda_l2=5.0, seed=RNG, verbose=-1, num_threads=4)

def qwk(yt, yp): return float(cohen_kappa_score(yt, yp, weights="quadratic"))

def tune_thresholds(y_true, pred):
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

# ---------- target encoding (leak-safe) ----------
TE_COLS = ["Breed1", "Breed2", "State", "Color1"]
SMOOTH = 20.0  # prior weight

def te_mapping(codes, targets):
    """smoothed mean per category; returns dict + global mean"""
    s = pd.DataFrame({"c": np.asarray(codes), "t": np.asarray(targets, dtype=float)})
    g = s.groupby("c")["t"].agg(["mean", "count"])
    gm = float(s["t"].mean())
    m = (g["mean"] * g["count"] + gm * SMOOTH) / (g["count"] + SMOOTH)
    return {int(k): float(v) for k, v in m.items()}, gm

def apply_te(codes, mapping, gm):
    return np.array([mapping.get(int(c), gm) for c in codes], dtype=float)

def build_X(idx, te_source_idx=None, oof_te=False, seed=RNG):
    """Feature matrix for rows idx. If te_source_idx given, TE maps come from
    those rows only. If oof_te, TE for idx rows is inner-OOF (for training)."""
    X = df[FEATS].iloc[idx].astype(float).reset_index(drop=True)
    if te_source_idx is None:
        return X
    for col in TE_COLS:
        name = col.lower() + "_te"
        if oof_te:
            vals = np.zeros(len(idx))
            skf = StratifiedKFold(5, shuffle=True, random_state=seed)
            codes_all = df[col].iloc[idx].to_numpy(); y_all = y[idx]
            for itr, iva in skf.split(codes_all, y_all):
                mp, gm = te_mapping(codes_all[itr], y_all[itr])
                vals[iva] = apply_te(codes_all[iva], mp, gm)
            X[name] = vals
        else:
            mp, gm = te_mapping(df[col].iloc[te_source_idx].to_numpy(), y[te_source_idx])
            X[name] = apply_te(df[col].iloc[idx].to_numpy(), mp, gm)
        # frequency of category in source (log)
        freq = pd.Series(df[col].iloc[te_source_idx]).value_counts(normalize=True)
        X[col.lower() + "_freq_log"] = np.log1p(
            df[col].iloc[idx].map(freq).fillna(0).to_numpy() * len(te_source_idx))
    return X

TE_FEATS = FEATS + [c.lower() + s for c in TE_COLS for s in ("_te", "_freq_log")]

def cv_eval(use_te, num_leaves=63, rounds=800, seed=RNG):
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    oof = np.zeros(len(df)); imp = np.zeros(len(TE_FEATS if use_te else FEATS))
    for tr, va in skf.split(df, y):
        if use_te:
            Xtr, Xva = build_X(tr, tr, oof_te=True, seed=seed), build_X(va, tr)
        else:
            Xtr, Xva = build_X(tr), build_X(va)
        m = lgb.train(dict(PARAMS, num_leaves=num_leaves),
                      lgb.Dataset(Xtr, y[tr]), num_boost_round=rounds)
        oof[va] = m.predict(Xva)
        imp += m.feature_importance(importance_type="gain")
    names = TE_FEATS if use_te else FEATS
    th, qt = tune_thresholds(y, oof)
    return oof, {
        "qwk_round": round(qwk(y, np.clip(np.round(oof), 0, 4).astype(int)), 4),
        "qwk_oof_threshold_tuned_optimistic": round(qt, 4), "oof_thresholds": th,
        "mae_continuous": round(float(mean_absolute_error(y, oof)), 4),
        "accuracy_round": round(float(accuracy_score(y, np.clip(np.round(oof), 0, 4).astype(int))), 4),
        "importance_gain_pct_top15": {n: round(float(v / imp.sum() * 100), 1)
            for n, v in sorted(zip(names, imp), key=lambda t: -t[1])[:15]},
    }

# ---------- experiments ----------
oof_num, R["cv_numeric_codes_63x800"] = cv_eval(False)
print("numeric codes:", R["cv_numeric_codes_63x800"]["qwk_round"])
oof_te, R["cv_target_encoding_63x800"] = cv_eval(True)
print("+target encoding:", R["cv_target_encoding_63x800"]["qwk_round"])
for leaves, rounds in [(47, 500), (47, 800), (63, 500), (31, 500)]:
    _, R[f"cv_te_{leaves}leaves_{rounds}rounds"] = cv_eval(True, leaves, rounds)
    print(f"TE {leaves}x{rounds}:", R[f"cv_te_{leaves}leaves_{rounds}rounds"]["qwk_round"])

# ---------- honest holdout for TE config (63x800) ----------
runs = []
for seed in (42, 1, 7, 123, 2026):
    tr_idx, ho_idx = train_test_split(np.arange(len(df)), test_size=0.2,
                                      stratify=y, random_state=seed)
    inner = StratifiedKFold(5, shuffle=True, random_state=seed)
    oof_in = np.zeros(len(tr_idx))
    for itr, iva in inner.split(tr_idx, y[tr_idx]):
        gtr, gva = tr_idx[itr], tr_idx[iva]
        m = lgb.train(PARAMS, lgb.Dataset(build_X(gtr, gtr, oof_te=True, seed=seed), y[gtr]),
                      num_boost_round=800)
        oof_in[iva] = m.predict(build_X(gva, gtr))
    th_inner, _ = tune_thresholds(y[tr_idx], oof_in)
    m = lgb.train(PARAMS, lgb.Dataset(build_X(tr_idx, tr_idx, oof_te=True, seed=seed), y[tr_idx]),
                  num_boost_round=800)
    pred_ho = m.predict(build_X(ho_idx, tr_idx))
    _, q_self = tune_thresholds(y[ho_idx], pred_ho)
    runs.append({
        "seed": seed, "thresholds_from_inner": th_inner,
        "holdout_qwk_round": round(qwk(y[ho_idx], np.clip(np.round(pred_ho), 0, 4).astype(int)), 4),
        "holdout_qwk_inner_thresholds": round(qwk(y[ho_idx], np.digitize(pred_ho, th_inner)), 4),
        "holdout_qwk_self_tuned_optimistic": round(q_self, 4),
        "holdout_mae_continuous": round(float(mean_absolute_error(y[ho_idx], pred_ho)), 4),
    })
    print("holdout TE", runs[-1])
agg = {k: {"mean": round(float(np.mean([r[k] for r in runs])), 4),
           "std": round(float(np.std([r[k] for r in runs])), 4)}
       for k in runs[0] if k not in ("seed", "thresholds_from_inner")}
R["holdout_honest_te"] = {"runs": runs, "aggregate": agg,
    "method": "5x stratified 80/20; TE maps + thresholds from train part only (inner OOF)"}

# ---------- final model: TE 63x800 on all data, ONNX export ----------
all_idx = np.arange(len(df))
X_all = build_X(all_idx, all_idx, oof_te=True)
final = lgb.train(PARAMS, lgb.Dataset(X_all, y), num_boost_round=800)
thresholds, q_tuned_full = tune_thresholds(y, oof_te)  # OOF of same config
R["final_thresholds_from_full_oof"] = {"thresholds": thresholds,
                                      "qwk_tuned_on_oof_optimistic": round(q_tuned_full, 4)}

from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType
import onnxruntime as ort

def export(model, X, paths):
    onx = convert_lightgbm(model, initial_types=[("input", FloatTensorType([None, X.shape[1]]))],
                           target_opset=12, zipmap=False)
    blob = onx.SerializeToString()
    for p in paths: p.write_bytes(blob)
    sess = ort.InferenceSession(str(paths[0]), providers=["CPUExecutionProvider"])
    sample = X.iloc[:2000].to_numpy(dtype=np.float32)
    out = sess.run(None, {"input": sample})[0].ravel()
    one = sample[:1]
    for _ in range(20): sess.run(None, {"input": one})
    t0 = time.perf_counter()
    for _ in range(500): sess.run(None, {"input": one})
    single = (time.perf_counter() - t0) / 500 * 1000
    batch = sample[:1000]; t0 = time.perf_counter()
    for _ in range(50): sess.run(None, {"input": batch})
    batch_ms = (time.perf_counter() - t0) / 50 * 1000
    return {"bytes": len(blob), "kb": round(len(blob) / 1024, 1),
            "gzip_kb": round(len(gzip.compress(blob, 9)) / 1024, 1),
            "n_features": int(X.shape[1]), "n_trees": int(model.num_trees()),
            "parity_max_abs_diff": float(np.max(np.abs(out - model.predict(X.iloc[:2000])))),
            "single_row_ms": round(single, 3), "batch1000_ms": round(batch_ms, 2)}

R["onnx_final_te_63x800"] = export(final, X_all,
    [MODELS / "adoption_speed_stage3.onnx", WEB / "model.onnx"])
print("ONNX final:", R["onnx_final_te_63x800"])
# medium alternative size check
med = lgb.train(dict(PARAMS, num_leaves=47), lgb.Dataset(X_all, y), num_boost_round=500)
R["onnx_medium_te_47x500"] = export(med, X_all, [MODELS / "adoption_speed_stage3_medium.onnx"])
print("ONNX medium:", R["onnx_medium_te_47x500"])

# ---------- meta for web (TE maps from full data, labels, thresholds) ----------
te_maps, freq_maps = {}, {}
for col in TE_COLS:
    mp, gm = te_mapping(df[col].to_numpy(), y)
    te_maps[col] = {"map": {str(k): round(v, 4) for k, v in mp.items()}, "global_mean": round(gm, 4)}
    freq = df[col].value_counts()
    freq_maps[col] = {str(int(k)): int(v) for k, v in freq.items()}
breeds = pd.read_csv(DATA / "breed_labels.csv")
colors = pd.read_csv(DATA / "color_labels.csv")
states = pd.read_csv(DATA / "state_labels.csv")
meta = {
    "feature_order": TE_FEATS,
    "thresholds": thresholds,
    "te_smooth": SMOOTH, "te_maps": te_maps, "freq_counts": freq_maps,
    "n_train": int(len(df)),
    "breeds": breeds.to_dict("records"),
    "colors": colors.to_dict("records"),
    "states": states.to_dict("records"),
    "keyword_groups": KEYWORD_GROUPS,
    "model_info": {"config": "LightGBM 63 leaves x 800 rounds, 68 features (60 + TE/freq x4)",
                   "holdout_qwk_inner_thresholds": agg["holdout_qwk_inner_thresholds"],
                   "cv_qwk_round": R["cv_target_encoding_63x800"]["qwk_round"]},
}
(WEB / "model_meta.json").write_text(json.dumps(meta, ensure_ascii=False))
R["web_meta_bytes"] = (WEB / "model_meta.json").stat().st_size
print("meta bytes:", R["web_meta_bytes"], "features:", len(TE_FEATS))

(ROOT / "stage3_results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=str))
print("saved stage3_results.json")

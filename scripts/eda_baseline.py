#!/usr/bin/env python3
"""PetFinder.my Adoption Prediction: EDA + AdoptionSpeed baseline.

Data (public mirror of the historical Kaggle dataset, see EDA_BASELINE.md):
  data/train.csv, data/breed_labels.csv, data/color_labels.csv, data/state_labels.csv
Outputs:
  eda_baseline_results.json  (all numbers cited in EDA_BASELINE.md)
Run:  .venv/bin/python eda_baseline.py
Deps: pandas, numpy, scikit-learn, lightgbm
"""
import json
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, mean_absolute_error
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RNG = 42

df = pd.read_csv(DATA / "train.csv")
breed = pd.read_csv(DATA / "breed_labels.csv")
color = pd.read_csv(DATA / "color_labels.csv")
state = pd.read_csv(DATA / "state_labels.csv")

# ---------- engineered columns (also used as model features) ----------
def add_features(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    desc = d["Description"].fillna("")
    d["desc_chars"] = desc.str.len()
    d["desc_words"] = desc.str.split().str.len().fillna(0).astype(int)
    d["has_desc"] = (d["desc_chars"] > 0).astype(int)
    name = d["Name"].fillna("")
    d["has_name"] = ((name.str.strip() != "") & (name.str.lower() != "no name")).astype(int)
    d["name_len"] = name.str.len()
    d["num_colors"] = ((d[["Color1", "Color2", "Color3"]] != 0).sum(axis=1)).astype(int)
    # BreedID 307 = Mixed Breed in breed_labels.csv
    d["is_mixed_breed"] = ((d["Breed1"] == 307) | (d["Breed2"] == 307)).astype(int)
    d["has_breed2"] = (d["Breed2"] != 0).astype(int)
    d["fee_is_zero"] = (d["Fee"] == 0).astype(int)
    d["fee_log1p"] = np.log1p(d["Fee"].clip(lower=0))
    d["age_log1p"] = np.log1p(d["Age"].clip(lower=0))
    # 1 = Yes for Vaccinated/Dewormed/Sterilized (2 = No, 3 = Not Sure)
    d["care_yes_count"] = ((d[["Vaccinated", "Dewormed", "Sterilized"]] == 1).sum(axis=1)).astype(int)
    d["has_photo"] = (d["PhotoAmt"] > 0).astype(int)
    d["has_video"] = (d["VideoAmt"] > 0).astype(int)
    return d

df = add_features(df)
y = df["AdoptionSpeed"].astype(int)

# ---------- EDA helpers ----------
def grp(col, order=None):
    g = df.groupby(col, observed=True)["AdoptionSpeed"]
    out = pd.DataFrame({
        "n": g.size(),
        "mean_speed": g.mean().round(3),
        "pct_fast_le1": (df.assign(f=(y <= 1)).groupby(col, observed=True)["f"].mean() * 100).round(1),
        "pct_never_4": (df.assign(f=(y == 4)).groupby(col, observed=True)["f"].mean() * 100).round(1),
    })
    if order is not None:
        out = out.reindex([o for o in order if o in out.index])
    return out

def binned(series, bins, labels):
    return grp(pd.cut(series, bins=bins, labels=labels, include_lowest=True), order=labels)

R = {}
R["shape"] = {"rows": int(len(df)), "raw_cols": 24}
R["target_counts"] = y.value_counts().sort_index().to_dict()
R["target_pct"] = (y.value_counts(normalize=True).sort_index() * 100).round(2).to_dict()
R["missing"] = {c: int(v) for c, v in df.isna().sum().items() if v > 0}
R["type_counts"] = df["Type"].value_counts().sort_index().to_dict()  # 1=Dog 2=Cat
R["desc_empty"] = int((df["desc_chars"] == 0).sum())
R["name_missing_or_noname"] = int((df["has_name"] == 0).sum())
R["photo_zero"] = int((df["PhotoAmt"] == 0).sum())
R["fee_zero"] = int((df["Fee"] == 0).sum())
R["age_describe"] = df["Age"].describe().round(2).to_dict()
R["fee_describe"] = df["Fee"].describe().round(2).to_dict()
R["photo_describe"] = df["PhotoAmt"].describe().round(2).to_dict()
R["desc_words_describe"] = df["desc_words"].describe().round(2).to_dict()
R["unique_rescuers"] = int(df["RescuerID"].nunique())
R["breed_label_rows"] = int(len(breed)); R["color_label_rows"] = int(len(color)); R["state_label_rows"] = int(len(state))

tables = {}
tables["type"] = grp("Type")
tables["age_bin"] = binned(df["Age"], [-1, 1, 3, 6, 12, 24, 60, 1000],
                           ["0-1m", "2-3m", "4-6m", "7-12m", "13-24m", "25-60m", "61m+"])
tables["photo_bin"] = binned(df["PhotoAmt"], [-1, 0, 1, 2, 3, 5, 100],
                             ["0", "1", "2", "3", "4-5", "6+"])
tables["desc_words_bin"] = binned(df["desc_words"], [-1, 0, 20, 50, 100, 200, 100000],
                                  ["0", "1-20", "21-50", "51-100", "101-200", "201+"])
tables["fee_bin"] = binned(df["Fee"], [-1, 0, 50, 100, 200, 500, 100000],
                           ["0", "1-50", "51-100", "101-200", "201-500", "501+"])
tables["has_name"] = grp("has_name")
tables["is_mixed_breed"] = grp("is_mixed_breed")
tables["care_yes_count"] = grp("care_yes_count")
tables["vaccinated"] = grp("Vaccinated")   # 1 Yes 2 No 3 Not Sure
tables["dewormed"] = grp("Dewormed")
tables["sterilized"] = grp("Sterilized")
tables["health"] = grp("Health")           # 1 Healthy 2 Minor 3 Serious 0 Not Specified
tables["maturity_size"] = grp("MaturitySize")  # 0 NS 1 Small 2 Medium 3 Large 4 Extra Large
tables["fur_length"] = grp("FurLength")     # 0 NS 1 Short 2 Medium 3 Long
tables["gender"] = grp("Gender")            # 1 Male 2 Female 3 Mixed
tables["quantity_bin"] = binned(df["Quantity"], [0, 1, 2, 5, 100], ["1", "2", "3-5", "6+"])
tables["has_video"] = grp("has_video")
tables["num_colors"] = grp("num_colors")
# breed (top by n) with names
bname = breed.set_index("BreedID")["BreedName"].to_dict()
bt = grp("Breed1").sort_values("n", ascending=False).head(12)
bt.index = [f"{i} {bname.get(i,'?')}" for i in bt.index]
tables["breed1_top12"] = bt
# state with names
sname = state.set_index("StateID")["StateName"].to_dict()
st = grp("State").sort_values("n", ascending=False)
st.index = [f"{sname.get(i,i)}" for i in st.index]
tables["state"] = st
# primary color with names
cname = color.set_index("ColorID")["ColorName"].to_dict()
ct = grp("Color1")
ct.index = [f"{cname.get(i,i)}" for i in ct.index]
tables["color1"] = ct

df["age_bin_tmp"] = pd.cut(df["Age"], [-1, 3, 12, 1000], labels=["0-3m", "4-12m", "13m+"])
tables["care_by_age"] = df.groupby(["age_bin_tmp", "care_yes_count"], observed=True)["AdoptionSpeed"].agg(["size", "mean"]).round(3).rename(columns={"size": "n", "mean": "mean_speed"}).reset_index().set_index(["age_bin_tmp", "care_yes_count"])
for k, t in tables.items():
    R[f"table_{k}"] = t.reset_index().rename(columns={"index": k}).to_dict("records")
    print(f"\n## {k}\n{t.to_string()}")

# correlations with target (Spearman)
num_cols = ["Age", "PhotoAmt", "VideoAmt", "Fee", "Quantity", "desc_words", "desc_chars",
            "care_yes_count", "num_colors", "MaturitySize", "FurLength", "Health"]
R["spearman_with_speed"] = {c: round(float(df[c].corr(y, method="spearman")), 3) for c in num_cols}
print("\nSpearman vs AdoptionSpeed:", R["spearman_with_speed"])

# ---------- baseline model: LightGBM regressor (ordinal), 5-fold stratified CV ----------
FEATURES = ["Type", "Age", "age_log1p", "Breed1", "Breed2", "Gender", "Color1", "Color2",
            "Color3", "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized",
            "Health", "Quantity", "Fee", "fee_log1p", "fee_is_zero", "State", "VideoAmt",
            "PhotoAmt", "has_photo", "has_video", "desc_chars", "desc_words", "has_desc",
            "has_name", "name_len", "num_colors", "is_mixed_breed", "has_breed2", "care_yes_count"]
CATS = ["Type", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3",
        "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health", "State"]
X = df[FEATURES].copy()
for c in CATS:
    X[c] = X[c].astype("category")

params = dict(objective="regression", metric="rmse", learning_rate=0.05, num_leaves=63,
              min_data_in_leaf=40, feature_fraction=0.85, bagging_fraction=0.85, bagging_freq=1,
              lambda_l2=5.0, seed=RNG, verbose=-1, num_threads=4)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RNG)
oof = np.zeros(len(df))
importance = np.zeros(len(FEATURES))
for tr, va in skf.split(X, y):
    model = lgb.train(params, lgb.Dataset(X.iloc[tr], y.iloc[tr]), num_boost_round=800)
    oof[va] = model.predict(X.iloc[va])
    importance += model.feature_importance(importance_type="gain")

pred_round = np.clip(np.round(oof), 0, 4).astype(int)
# threshold search on OOF (optimistic; reported separately) - fast QWK via confusion matrix
def qwk_fast(y_true, y_pred):
    O = np.zeros((5, 5))
    np.add.at(O, (y_true, y_pred), 1)
    W = (np.subtract.outer(range(5), range(5)) ** 2) / 16.0
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    return 1 - (W * O).sum() / (W * E).sum()
best = (cohen_kappa_score(y, pred_round, weights="quadratic"), None)
grid = np.arange(0.2, 3.9, 0.05)
yv = y.to_numpy()
for i0, t0 in enumerate(grid):
    for i1 in range(i0 + 1, len(grid)):
        for i2 in range(i1 + 1, len(grid)):
            base = np.digitize(oof, [t0, grid[i1], grid[i2]])
            for i3 in range(i2 + 1, len(grid)):
                p = base + (oof >= grid[i3])
                q = qwk_fast(yv, p)
                if q > best[0]:
                    best = (q, [round(float(t), 2) for t in (t0, grid[i1], grid[i2], grid[i3])])

# naive baselines
maj = np.full(len(df), y.mode()[0])
R["model"] = {
    "features": FEATURES,
    "cv": "5-fold stratified, seed 42",
    "qwk_round": round(float(cohen_kappa_score(y, pred_round, weights="quadratic")), 4),
    "qwk_oof_threshold_tuned": round(float(best[0]), 4),
    "oof_thresholds": best[1],
    "mae_round": round(float(mean_absolute_error(y, pred_round)), 4),
    "mae_continuous": round(float(mean_absolute_error(y, oof)), 4),
    "accuracy_round": round(float(accuracy_score(y, pred_round)), 4),
    "majority_class": int(y.mode()[0]),
    "majority_accuracy": round(float(accuracy_score(y, maj)), 4),
    "majority_qwk": round(float(cohen_kappa_score(y, maj, weights="quadratic")), 4),
    "pred_dist_round": pd.Series(pred_round).value_counts().sort_index().to_dict(),
}
imp = pd.Series(importance, index=FEATURES).sort_values(ascending=False)
R["feature_importance_gain_pct"] = (imp / imp.sum() * 100).round(2).to_dict()
print("\nModel:", json.dumps(R["model"], indent=1))
print("\nImportance %:\n", (imp / imp.sum() * 100).round(2).to_string())

# ---------- counterfactual "profile fix" simulation on full-data model ----------
full = lgb.train(params, lgb.Dataset(X, y), num_boost_round=800)
base_pred = full.predict(X)

def intervene(name, mask, changes):
    Xm = X.copy()
    for col, val in changes.items():
        if callable(val):
            Xm.loc[mask, col] = val(df.loc[mask])
        else:
            Xm.loc[mask, col] = val
    for c in CATS:
        Xm[c] = Xm[c].astype("category")
    delta = full.predict(Xm) - base_pred
    return {"intervention": name, "n_affected": int(mask.sum()),
            "mean_pred_speed_change_affected": round(float(delta[mask].mean()), 4) if mask.sum() else None}

R["counterfactuals"] = [
    intervene("PhotoAmt 0-1 -> 5 photos", df["PhotoAmt"] <= 1,
              {"PhotoAmt": 5, "has_photo": 1}),
    intervene("PhotoAmt 2-3 -> 6 photos", df["PhotoAmt"].between(2, 3), {"PhotoAmt": 6}),
    intervene("Description <21 words -> 100 words", df["desc_words"] < 21,
              {"desc_words": 100, "desc_chars": 550, "has_desc": 1}),
    intervene("No name -> has name", df["has_name"] == 0, {"has_name": 1, "name_len": 5}),
    intervene("Fee >0 -> 0 (free)", df["Fee"] > 0, {"Fee": 0, "fee_log1p": 0.0, "fee_is_zero": 1}),
    intervene("Vaccinated NotSure/No -> Yes", df["Vaccinated"] != 1,
              {"Vaccinated": 1, "care_yes_count": lambda d: np.minimum(d["care_yes_count"] + 1, 3)}),
    intervene("Sterilized NotSure/No -> Yes (age>=4m)", (df["Sterilized"] != 1) & (df["Age"] >= 4),
              {"Sterilized": 1, "care_yes_count": lambda d: np.minimum(d["care_yes_count"] + 1, 3)}),
    intervene("Add video (VideoAmt 0 -> 1)", df["VideoAmt"] == 0, {"VideoAmt": 1, "has_video": 1}),
    intervene("All profile fixes combined (photo>=5, desc>=100w, name, care all Yes)",
              pd.Series(True, index=df.index),
              {"PhotoAmt": lambda d: np.maximum(d["PhotoAmt"], 5), "has_photo": 1,
               "desc_words": lambda d: np.maximum(d["desc_words"], 100),
               "desc_chars": lambda d: np.maximum(d["desc_chars"], 550), "has_desc": 1,
               "has_name": 1, "name_len": lambda d: np.maximum(d["name_len"], 5),
               "Vaccinated": 1, "Dewormed": 1, "Sterilized": 1, "care_yes_count": 3}),
    intervene("Profile fixes only (photo>=5, desc>=100w, name; care untouched)",
              pd.Series(True, index=df.index),
              {"PhotoAmt": lambda d: np.maximum(d["PhotoAmt"], 5), "has_photo": 1,
               "desc_words": lambda d: np.maximum(d["desc_words"], 100),
               "desc_chars": lambda d: np.maximum(d["desc_chars"], 550), "has_desc": 1,
               "has_name": 1, "name_len": lambda d: np.maximum(d["name_len"], 5)}),
]
print("\nCounterfactuals:")
for c in R["counterfactuals"]:
    print(c)

(ROOT / "eda_baseline_results.json").write_text(json.dumps(R, indent=1, ensure_ascii=False, default=str))
print("\nWrote", ROOT / "eda_baseline_results.json")

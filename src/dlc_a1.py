# %% [markdown]
# # DLC Assignment 1: Leakage-Free Data Preparation and MLP-Based Intrusion Detection
# Dataset: CIC-IDS2017 `MachineLearningCSV.zip` (8 CSV files, **not** included in the repository).
#
# Run this notebook top to bottom. All numbers in the report come from the outputs below; nothing is hardcoded.
# Team extension ("leakage-aware IDS audit"): (E1) Destination Port ablation, (E2) leave-one-attack-out generalisation.
# Both extensions use the **validation** set only, so the test set is evaluated once (Task 5) and once for the naive pipeline (Task 6).

# %%
import os, re, glob, json, time, random, hashlib, platform, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import sklearn, torch, torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             confusion_matrix, f1_score, precision_score, recall_score)
warnings.filterwarnings("ignore", category=FutureWarning)

# ---- configuration -------------------------------------------------------------------------
SEED = 42                                   # fixed seed for numpy / python / torch / sklearn
DATA_DIR = os.environ.get("DLC_DATA", "data")  # folder with the 8 CSV files
MAX_ROWS_PER_FILE = None                    # e.g. 200_000 for a reduced copy on small RAM (state it in the report!)
FAST = os.environ.get("DLC_FAST") == "1"    # tiny settings, only for smoke tests on synthetic data
OUT = os.environ.get("DLC_OUT", "outputs")
os.makedirs(f"{OUT}/figures", exist_ok=True); os.makedirs(f"{OUT}/tables", exist_ok=True)
SUBSAMPLE_N = 20_000 if FAST else 200_000   # stratified subsample of train used only for hyperparameter search
MLP_EPOCHS, MLP_PATIENCE, MLP_SEEDS = (3, 2, [0, 1]) if FAST else (30, 5, [0, 1, 2])

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(max(1, os.cpu_count() or 1))
env = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
           sklearn=sklearn.__version__, torch=torch.__version__, platform=platform.platform(),
           cpu_count=os.cpu_count(), seed=SEED)
print(json.dumps(env, indent=1))

def save_table(df, name):
    df.to_csv(f"{OUT}/tables/{name}.csv")
    return df

# %% [markdown]
# ## Task 1: Data audit

# %%
files = sorted(glob.glob(f"{DATA_DIR}/*.csv"))
assert len(files) == 8, f"expected 8 CSV files in {DATA_DIR}, found {len(files)}"
frames = []
for f in files:
    d = pd.read_csv(f, encoding="latin1", nrows=MAX_ROWS_PER_FILE, low_memory=False)
    d.columns = d.columns.str.strip()
    cols = [c for c in d.columns if c != "Label"]
    d[cols] = d[cols].apply(pd.to_numeric, errors="coerce").astype("float32")
    d["day"] = os.path.basename(f).replace(".pcap_ISCX.csv", "")
    frames.append(d)
raw = pd.concat(frames, ignore_index=True); del frames
FEAT_RAW = [c for c in raw.columns if c not in ("Label", "day")]
print("rows:", len(raw), "| features:", len(FEAT_RAW), "| memory MB:", round(raw.memory_usage(deep=True).sum() / 1e6))

# %%
# label strings (check encoding problems) + distribution per day and per attack label
print("raw label strings:", [repr(x) for x in sorted(raw["Label"].astype(str).unique())])
lab_day = pd.crosstab(raw["day"], raw["Label"].astype(str).str.strip())
lab_all = raw["Label"].astype(str).str.strip().value_counts().to_frame("rows")
lab_all["share_%"] = (100 * lab_all["rows"] / len(raw)).round(4)
display(lab_day.T) if "display" in globals() else print(lab_day.T)
print(lab_all)
save_table(lab_day, "audit_label_by_day"); save_table(lab_all, "audit_label_counts")

# %%
# duplicates, conflicting labels, NaN / Inf, negatives, constant and identical columns
KEY = FEAT_RAW + ["Label"]
n_dup = int(raw.duplicated(subset=KEY).sum())
uniq = raw.drop_duplicates(subset=KEY)
conf_mask = uniq.duplicated(subset=FEAT_RAW, keep=False)
n_conf_rows = int(conf_mask.sum())
n_conf_vectors = int(uniq[conf_mask].drop_duplicates(subset=FEAT_RAW).shape[0])
print(f"exact duplicate rows (features+label, ignoring day): {n_dup} ({100*n_dup/len(raw):.2f}%)")
print(f"unique rows involved in label conflicts: {n_conf_rows}; distinct conflicting feature vectors: {n_conf_vectors}")

Xr = raw[FEAT_RAW]
nan_cnt = Xr.isna().sum(); inf_cnt = pd.Series(np.isinf(Xr.values).sum(0), index=FEAT_RAW)
neg_cnt = (Xr < 0).sum()
const_cols = [c for c in FEAT_RAW if Xr[c].nunique(dropna=False) <= 1]

def find_identical_cols(X):
    """map dropped_col -> kept_col for columns with exactly equal values (NaN-aware)."""
    sig = {}
    for c in X.columns:
        k = hashlib.md5(pd.util.hash_pandas_object(X[c], index=False).values.tobytes()).hexdigest()
        sig.setdefault(k, []).append(c)
    out = {}
    for group in sig.values():
        keep = group[0]
        for other in group[1:]:
            if X[keep].equals(X[other]): out[other] = keep
    return out
dup_cols = find_identical_cols(Xr)
print("NaN per column:\n", nan_cnt[nan_cnt > 0].to_dict())
print("Inf per column:\n", inf_cnt[inf_cnt > 0].to_dict())
print("negative values per column:\n", neg_cnt[neg_cnt > 0].to_dict())
print("constant columns:", const_cols)
print("identical columns (dropped -> kept):", dup_cols)

# %%
audit = pd.DataFrame([
    ("Rows / features", f"{len(raw)} / {len(FEAT_RAW)}", "Size of the raw data before any change."),
    ("Exact duplicate rows", f"{n_dup} ({100*n_dup/len(raw):.2f}%)", "Copies land on both sides of a random split, so test rows were already seen in training."),
    ("Conflicting duplicates", f"{n_conf_rows} rows / {n_conf_vectors} vectors", "Same features, different label: label noise, no model can be right on both."),
    ("NaN values", f"{int(nan_cnt.sum())} in {int((nan_cnt>0).sum())} col(s)", "Must be imputed with statistics learned on train only."),
    ("Infinity values", f"{int(inf_cnt.sum())} in {int((inf_cnt>0).sum())} col(s)", "Break scalers; convert to NaN, then impute."),
    ("Negative values", f"{int(neg_cnt.sum())} in {int((neg_cnt>0).sum())} col(s)", "Impossible for durations/sizes; sentinel or extraction errors: flag then clip."),
    ("Constant columns", f"{len(const_cols)}", "No information; removed by a train-fitted VarianceThreshold."),
    ("Identical columns", f"{len(dup_cols)}", "Redundant copies; drop before deduplication."),
    ("Label encoding", f"{sum(bool(re.search(r'[^ -~]', str(l))) for l in raw['Label'].unique())} label(s) with non-ASCII chars", "Broken dash in Web Attack labels would split one class into two."),
    ("Port as feature", "Destination Port present" if "Destination Port" in FEAT_RAW else "absent", "Model can learn the port of a testbed attack instead of behaviour."),
], columns=["Finding", "Count", "Conclusion"]).set_index("Finding")
save_table(audit, "audit_table"); audit

# %% [markdown]
# ### Task 1 questions (answer in the report in your own words)
# * Most dangerous problem for evaluation: exact duplicates across a random split (inflates all metrics).
# * Benign-only day (Monday): clean baseline of normal behaviour; useful to estimate the false-alarm rate.

# %% [markdown]
# ## Task 2: Cleaning and leakage-free splits
# Order: (1) drop duplicated columns, (2) repair labels, (3) Inf -> NaN, (4) flag+clip negatives, (5) drop exact duplicates,
# (6) resolve conflicts, (7) split. Destination Port is **dropped** in the main pipeline (kept as a column only for extension E1).

# %%
USE_PORT = False
df = raw.drop(columns=list(dup_cols.keys())).copy()
if "Fwd Header Length.1" in df.columns: df = df.drop(columns=["Fwd Header Length.1"])
df["Label"] = df["Label"].astype(str).str.strip().map(lambda s: re.sub(r"[^\x20-\x7e]", "-", s))
print("labels after repair:", sorted(df["Label"].unique()))

BASE = [c for c in df.columns if c not in ("Label", "day", "Destination Port")]
X = df[BASE]
df[BASE] = X.mask(np.isinf(X))                       # Inf -> NaN (imputed later on train only)
neg_cols = [c for c in BASE if (df[c] < 0).any()]
for c in neg_cols:                                   # flag column keeps the information that the value was negative
    df[c + "__neg"] = (df[c] < 0).astype("float32"); df[c] = df[c].clip(lower=0)
FEAT = BASE + [c + "__neg" for c in neg_cols]
print(f"negative handling: flag+clip on {len(neg_cols)} columns -> {len(FEAT)} features")

n_before = len(df)
df = df.drop_duplicates(subset=FEAT + ["Label"]).reset_index(drop=True)
n_after_dedup = len(df)
conflict = df.duplicated(subset=FEAT, keep=False)
n_conflict = int(conflict.sum())
df = df[~conflict].reset_index(drop=True)   # drop ALL copies of conflicting vectors: truth is unknown
df["y"] = (df["Label"] != "BENIGN").astype("int8")
print(f"rows before dedup: {n_before} | after exact dedup: {n_after_dedup} | conflicting rows dropped: {n_conflict} | final: {len(df)}")
print(df["y"].value_counts().to_dict())
pd.DataFrame({"stage": ["raw", "after exact dedup", "after conflict removal"],
              "rows": [n_before, n_after_dedup, len(df)]}).to_csv(f"{OUT}/tables/dedup_counts.csv", index=False)

# %%
idx = np.arange(len(df)); y_all = df["y"].values
tr, tmp = train_test_split(idx, test_size=0.30, stratify=y_all, random_state=SEED)
va, te = train_test_split(tmp, test_size=0.50, stratify=y_all[tmp], random_state=SEED)
ytr, yva, yte = y_all[tr], y_all[va], y_all[te]
split_tab = pd.DataFrame({"rows": [len(tr), len(va), len(te)],
                          "attacks": [int(ytr.sum()), int(yva.sum()), int(yte.sum())],
                          "attack_share_%": [100*ytr.mean(), 100*yva.mean(), 100*yte.mean()]},
                         index=["train", "val", "test"]).round(3)
print(split_tab); save_table(split_tab, "split_sizes")

# %%
# preprocessing: every data-dependent step lives in a Pipeline and is fitted on TRAIN only
def build_pre():
    return Pipeline([("impute", SimpleImputer(strategy="median")),          # learns medians
                     ("log1p", FunctionTransformer(np.log1p)),               # stateless
                     ("var", VarianceThreshold(0.0)),                        # learns which columns are constant
                     ("scale", StandardScaler())])                           # learns mean/std
pre = build_pre()
Xtr = pre.fit_transform(df.loc[tr, FEAT]).astype("float32")   # fit on train
Xva = pre.transform(df.loc[va, FEAT]).astype("float32")       # transform only
Xte = pre.transform(df.loc[te, FEAT]).astype("float32")       # transform only
print("features after preprocessing:", Xtr.shape[1], "| val:", Xva.shape, "| test:", Xte.shape)

# %%
# proof of independence: hash every feature vector, intersect hash sets of the splits
h = pd.util.hash_pandas_object(df[FEAT], index=False).values
H = {"train": set(h[tr]), "val": set(h[va]), "test": set(h[te])}
overlap = {"train∩val": len(H["train"] & H["val"]), "train∩test": len(H["train"] & H["test"]), "val∩test": len(H["val"] & H["test"])}
print("hash overlaps:", overlap, "| unique hashes per split:", {k: len(v) for k, v in H.items()}, "| rows:", {"train": len(tr), "val": len(va), "test": len(te)})
assert sum(overlap.values()) == 0
# manifest: row indices (of the cleaned frame) + row hashes; with the seed anyone can rebuild the split
np.savez_compressed(f"{OUT}/split_manifest.npz", train_idx=tr, val_idx=va, test_idx=te,
                    train_hash=h[tr], val_hash=h[va], test_hash=h[te], seed=SEED)
print("manifest saved")

# %% [markdown]
# ## Task 3: Classical baselines (hyperparameters chosen on validation PR-AUC only)

# %%
def pr_auc(y, p): return average_precision_score(y, p)
sub_pos, _ = train_test_split(np.arange(len(tr)), train_size=min(SUBSAMPLE_N, int(0.8 * len(tr))), stratify=ytr, random_state=SEED)
Xs, ys = Xtr[sub_pos], ytr[sub_pos]
rows = []
for C in [0.01, 0.1, 1.0, 10.0]:
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=300, random_state=SEED).fit(Xs, ys)
    rows.append(("LogReg", f"C={C}", pr_auc(yva, m.predict_proba(Xva)[:, 1])))
for lr in [0.05, 0.1, 0.2]:
    for leaves in [31, 63]:
        m = HistGradientBoostingClassifier(learning_rate=lr, max_leaf_nodes=leaves, max_iter=100 if FAST else 200,
                                           class_weight="balanced", early_stopping=False, random_state=SEED).fit(Xs, ys)
        rows.append(("HistGB", f"lr={lr}, leaves={leaves}", pr_auc(yva, m.predict_proba(Xva)[:, 1])))
tune = pd.DataFrame(rows, columns=["model", "params", "val_PR_AUC"])
print(tune.to_string(index=False)); save_table(tune.set_index("model"), "baseline_tuning")
best_lr_C = float(tune[tune.model == "LogReg"].sort_values("val_PR_AUC").iloc[-1].params.split("=")[1])
bp = tune[tune.model == "HistGB"].sort_values("val_PR_AUC").iloc[-1].params
best_hgb = dict(learning_rate=float(re.search(r"lr=([\d.]+)", bp).group(1)), max_leaf_nodes=int(re.search(r"leaves=(\d+)", bp).group(1)))
print("chosen: LogReg", best_lr_C, "| HistGB", best_hgb)

# %%
# final baselines are trained on the FULL training set (tuning used only the subsample above)
HGB_ITERS = 100 if FAST else 200
t0 = time.perf_counter(); lr_final = LogisticRegression(C=best_lr_C, class_weight="balanced", max_iter=300, random_state=SEED).fit(Xtr, ytr); t_lr = time.perf_counter() - t0
t0 = time.perf_counter(); hgb_final = HistGradientBoostingClassifier(**best_hgb, max_iter=HGB_ITERS, class_weight="balanced", early_stopping=False, random_state=SEED).fit(Xtr, ytr); t_hgb = time.perf_counter() - t0
def infer_time(predict, X, n=10_000, reps=5):
    xb = X[:n]; ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); predict(xb); ts.append(time.perf_counter() - t0)
    return float(np.median(ts)) * (n / len(xb))
inf_lr = infer_time(lr_final.predict_proba, Xva); inf_hgb = infer_time(hgb_final.predict_proba, Xva)
print(f"LogReg train {t_lr:.1f}s, infer/10k {inf_lr*1000:.1f} ms | HistGB train {t_hgb:.1f}s, infer/10k {inf_hgb*1000:.1f} ms")

# %% [markdown]
# ## Task 4: MLP in PyTorch (own training loop)

# %%
class MLP(nn.Module):
    def __init__(self, d, hidden=(256, 128), p=0.3):
        super().__init__()
        layers, prev = [], d
        for h_ in hidden: layers += [nn.Linear(prev, h_), nn.ReLU(), nn.Dropout(p)]; prev = h_
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x).squeeze(-1)

@torch.no_grad()
def predict_proba(model, X, bs=65536):
    model.eval(); out = []
    for i in range(0, len(X), bs): out.append(torch.sigmoid(model(torch.from_numpy(X[i:i+bs]))).numpy())
    return np.concatenate(out)

# pos_weight = n_negative / n_positive on TRAIN: one attack counts as much as the ratio of benign rows in the loss
POS_WEIGHT = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
print("pos_weight:", round(POS_WEIGHT, 3))

def train_mlp(seed, epochs=MLP_EPOCHS, patience=MLP_PATIENCE, bs=2048, lr=1e-3, wd=1e-5):
    torch.manual_seed(seed); np.random.seed(seed); g = torch.Generator().manual_seed(seed)
    model = MLP(Xtr.shape[1]); opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(POS_WEIGHT))
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr.astype("float32"))
    Xv, yv = torch.from_numpy(Xva), torch.from_numpy(yva.astype("float32"))
    hist, best, bad, best_state, t0 = [], -1.0, 0, None, time.perf_counter()
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(Xt), generator=g); tot = 0.0
        for i in range(0, len(Xt), bs):
            b = perm[i:i+bs]; opt.zero_grad(); loss = lossf(model(Xt[b]), yt[b]); loss.backward(); opt.step(); tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            vlogit = torch.cat([model(Xv[i:i+65536]) for i in range(0, len(Xv), 65536)])
            vloss = lossf(vlogit, yv).item(); vprob = torch.sigmoid(vlogit).numpy()
        ap = pr_auc(yva, vprob); hist.append((ep + 1, tot / len(Xt), vloss, ap))
        print(f"seed {seed} epoch {ep+1:02d} train_loss {tot/len(Xt):.4f} val_loss {vloss:.4f} val_PR-AUC {ap:.5f}")
        if ap > best: best, bad, best_state = ap, 0, {k: v.clone() for k, v in model.state_dict().items()}   # keep best checkpoint
        else:
            bad += 1
            if bad >= patience: print("early stopping"); break
    train_time = time.perf_counter() - t0
    model.load_state_dict(best_state); torch.save(best_state, f"{OUT}/mlp_seed{seed}.pt")
    return model, pd.DataFrame(hist, columns=["epoch", "train_loss", "val_loss", "val_PR_AUC"]), best, train_time

# %%
mlps, hists, mlp_val_ap, mlp_time = {}, {}, {}, {}
for s in MLP_SEEDS:
    mlps[s], hists[s], mlp_val_ap[s], mlp_time[s] = train_mlp(s)
n_params = sum(p.numel() for p in mlps[MLP_SEEDS[0]].parameters())
mlp_infer = infer_time(lambda x: predict_proba(mlps[MLP_SEEDS[0]], x), Xva)
seed_tab = pd.DataFrame({"val_PR_AUC": mlp_val_ap, "train_time_s": mlp_time}).T
seed_tab["mean"] = seed_tab.mean(axis=1); seed_tab["std"] = seed_tab[MLP_SEEDS].std(axis=1)
print(seed_tab.round(5)); print(f"parameters: {n_params} | inference per 10k flows: {mlp_infer*1000:.1f} ms")
save_table(seed_tab, "mlp_seeds")

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for s in MLP_SEEDS:
    ax[0].plot(hists[s].epoch, hists[s].train_loss, "--", label=f"train, seed {s}"); ax[0].plot(hists[s].epoch, hists[s].val_loss, label=f"val, seed {s}")
    ax[1].plot(hists[s].epoch, hists[s].val_PR_AUC, label=f"seed {s}")
ax[0].set(xlabel="epoch", ylabel="weighted BCE loss", title="Training and validation loss"); ax[1].set(xlabel="epoch", ylabel="validation PR-AUC", title="Validation PR-AUC")
ax[0].legend(fontsize=7); ax[1].legend(fontsize=7); plt.tight_layout(); plt.savefig(f"{OUT}/figures/learning_curves.png", dpi=200); plt.show()

# %% [markdown]
# ## Task 5: Evaluation on the untouched test set (executed once)

# %%
def thr_max_f1(y, p):
    pr, rc, th = precision_recall_curve(y, p); f1 = 2 * pr * rc / (pr + rc + 1e-12)
    return float(th[np.nanargmax(f1[:-1])])
def metrics(y, p, t):
    pred = (p >= t).astype(int); tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(PR_AUC=pr_auc(y, p), F1=f1_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred), FPR=fp / (fp + tn), ROC_AUC=roc_auc_score(y, p), TP=tp, FP=fp, TN=tn, FN=fn)
probs = {"LogReg": (lr_final.predict_proba(Xva)[:, 1], lr_final.predict_proba(Xte)[:, 1]),
         "HistGB": (hgb_final.predict_proba(Xva)[:, 1], hgb_final.predict_proba(Xte)[:, 1])}
for s in MLP_SEEDS: probs[f"MLP seed {s}"] = (predict_proba(mlps[s], Xva), predict_proba(mlps[s], Xte))
thr = {k: thr_max_f1(yva, v[0]) for k, v in probs.items()}          # rule: maximum validation F1
res = pd.DataFrame({k: metrics(yte, v[1], thr[k]) for k, v in probs.items()}).T
res["threshold"] = pd.Series(thr)
mlp_rows = res.loc[[f"MLP seed {s}" for s in MLP_SEEDS], ["PR_AUC", "F1", "precision", "recall", "FPR", "ROC_AUC"]].astype(float)
summary = pd.concat([res.loc[["LogReg", "HistGB"], ["PR_AUC", "F1", "precision", "recall", "FPR", "ROC_AUC"]].astype(float),
                     pd.DataFrame([mlp_rows.mean()], index=["MLP (mean of seeds)"]), pd.DataFrame([mlp_rows.std()], index=["MLP (std of seeds)"])])
summary["train_time_s"] = [t_lr, t_hgb, np.mean(list(mlp_time.values())), np.std(list(mlp_time.values()))]
summary["infer_ms_per_10k"] = [inf_lr * 1000, inf_hgb * 1000, mlp_infer * 1000, np.nan]
print(res.round(5).to_string()); print(); print(summary.round(5).to_string())
save_table(res, "test_results_all"); save_table(summary, "test_results_summary")
best_name = max(["LogReg", "HistGB"] + [f"MLP seed {s}" for s in MLP_SEEDS], key=lambda k: pr_auc(yva, probs[k][0]))   # best chosen on VAL
print("best model by validation PR-AUC:", best_name)
print(f"false alarms per day at 1M flows/day for {best_name}: {res.loc[best_name,'FPR']*1_000_000:.0f}")

# %%
pbest, tbest = probs[best_name][1], thr[best_name]; pred_best = (pbest >= tbest).astype(int)
cm = confusion_matrix(yte, pred_best, labels=[0, 1])
fig, ax = plt.subplots(figsize=(3.6, 3.2)); ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2): ax.text(j, i, f"{cm[i,j]:,}", ha="center", va="center")
ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["BENIGN", "ATTACK"], yticklabels=["BENIGN", "ATTACK"], xlabel="predicted", ylabel="true", title=best_name)
plt.tight_layout(); plt.savefig(f"{OUT}/figures/confusion_matrix.png", dpi=200); plt.show()
te_lab = df.loc[te, "Label"].values
per = pd.DataFrame({"label": te_lab, "hit": pred_best}).groupby("label").agg(total=("hit", "size"), detected=("hit", "sum"))
per.loc[per.index != "BENIGN", "recall"] = per.detected / per.total
per.loc["BENIGN", "detected"] = per.loc["BENIGN", "total"] - per.loc["BENIGN", "detected"]   # BENIGN row: correctly passed
per["note"] = np.where((per.total < 50) & (per.index != "BENIGN"), "few examples: report counts only", "")
print(per.round(4).to_string()); save_table(per, "per_label_recall")

# %%
cols_show = [c for c in ["Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Flow Bytes/s", "Flow Packets/s", "Packet Length Mean"] if c in df.columns]
te_df = df.loc[te].copy(); te_df["p_attack"] = pbest; te_df["pred"] = pred_best
fn_ = te_df[(te_df.y == 1) & (te_df.pred == 0)]; fp_ = te_df[(te_df.y == 0) & (te_df.pred == 1)]
print("FN by label:\n", fn_["Label"].value_counts().head(10)); print("\nFP by day:\n", fp_["day"].value_counts().head(10))
err = pd.concat([fn_.sample(min(10, len(fn_)), random_state=SEED), fp_.sample(min(10, len(fp_)), random_state=SEED)])
print(err[["day", "Label", "p_attack", "pred"] + cols_show].to_string()); save_table(err[["day", "Label", "p_attack", "pred"] + cols_show], "misclassified_examples")

# %% [markdown]
# ## Task 6: Leakage experiment (naive pipeline: no dedup, scaler on all data, random split of raw rows)

# %%
naive = raw.copy()
naive["Label"] = naive["Label"].astype(str).str.strip().map(lambda s: re.sub(r"[^\x20-\x7e]", "-", s))
Xn = naive[BASE]; Xn = Xn.mask(np.isinf(Xn)).clip(lower=0); yn = (naive["Label"] != "BENIGN").astype("int8").values
Xn_all = StandardScaler().fit_transform(np.log1p(SimpleImputer(strategy="median").fit_transform(Xn))).astype("float32")  # LEAK: fitted on all rows
i_tr, i_tmp = train_test_split(np.arange(len(naive)), test_size=0.30, stratify=yn, random_state=SEED)        # LEAK: random split, copies on both sides
i_va, i_te = train_test_split(i_tmp, test_size=0.50, stratify=yn[i_tmp], random_state=SEED)
hn = pd.util.hash_pandas_object(Xn, index=False).values
n_copy = int(np.isin(hn[i_te], hn[i_tr]).sum())
print(f"naive test rows with an exact copy in naive train: {n_copy} / {len(i_te)} ({100*n_copy/len(i_te):.2f}%)")
hgb_n = HistGradientBoostingClassifier(**best_hgb, max_iter=HGB_ITERS, class_weight="balanced", early_stopping=False, random_state=SEED).fit(Xn_all[i_tr], yn[i_tr])
pv, pt = hgb_n.predict_proba(Xn_all[i_va])[:, 1], hgb_n.predict_proba(Xn_all[i_te])[:, 1]
naive_m = metrics(yn[i_te], pt, thr_max_f1(yn[i_va], pv))
side = pd.DataFrame({"clean HistGB": res.loc["HistGB", ["PR_AUC", "F1", "precision", "recall", "FPR", "ROC_AUC"]].astype(float),
                     "naive HistGB": pd.Series(naive_m)[["PR_AUC", "F1", "precision", "recall", "FPR", "ROC_AUC"]].astype(float)})
side["abs_change"] = side["naive HistGB"] - side["clean HistGB"]
side["error_ratio (1-metric)"] = (1 - side["naive HistGB"]) / (1 - side["clean HistGB"])
print(side.round(5).to_string()); save_table(side, "leakage_comparison")

# %% [markdown]
# ## Team extensions (validation set only)
# **E1 Destination Port ablation** and **E2 leave-one-attack-out**: does the detector find behaviour or testbed artefacts?

# %%
def hgb_fit(X, y): return HistGradientBoostingClassifier(**best_hgb, max_iter=HGB_ITERS, class_weight="balanced", early_stopping=False, random_state=SEED).fit(X, y)
def rec_at_fpr(y, p, labels, target_fpr=0.01):
    t = np.quantile(p[y == 0], 1 - target_fpr)      # threshold giving the target FPR on validation benign rows
    return {l: float((p[labels == l] >= t).mean()) for l in np.unique(labels[y == 1])}
va_lab = df.loc[va, "Label"].values
# E1
pre_p = build_pre(); Xtr_p = pre_p.fit_transform(df.loc[tr, FEAT + ["Destination Port"]]).astype("float32"); Xva_p = pre_p.transform(df.loc[va, FEAT + ["Destination Port"]]).astype("float32")
m_np, m_p = hgb_fit(Xs, ys), hgb_fit(Xtr_p[sub_pos], ytr[sub_pos])
r_np, r_p = rec_at_fpr(yva, m_np.predict_proba(Xva)[:, 1], va_lab), rec_at_fpr(yva, m_p.predict_proba(Xva_p)[:, 1], va_lab)
e1 = pd.DataFrame({"no_port_recall@1%FPR": r_np, "with_port_recall@1%FPR": r_p}); e1["n_val"] = pd.Series(va_lab[yva == 1]).value_counts()
e1["delta"] = e1.iloc[:, 1] - e1.iloc[:, 0]
print("val PR-AUC no port:", round(pr_auc(yva, m_np.predict_proba(Xva)[:, 1]), 5), "| with port:", round(pr_auc(yva, m_p.predict_proba(Xva_p)[:, 1]), 5))
print(e1.round(4).to_string()); save_table(e1, "ext_port_ablation")

# %%
# E2: train without one attack family; can the model still flag it on validation at 1% FPR?
cands = [l for l, c in pd.Series(va_lab[yva == 1]).value_counts().items() if c >= 20][:5]
rows = []
for atk in cands:
    keep = df.loc[tr, "Label"].values[sub_pos] != atk
    m_wo = hgb_fit(Xs[keep], ys[keep]); p_wo = m_wo.predict_proba(Xva)[:, 1]
    rows.append((atk, int((va_lab == atk).sum()), rec_at_fpr(yva, p_wo, va_lab)[atk], r_np[atk]))
e2 = pd.DataFrame(rows, columns=["held_out_attack", "n_val", "recall_unseen@1%FPR", "recall_seen@1%FPR"]).set_index("held_out_attack")
print(e2.round(4).to_string()); save_table(e2, "ext_leave_one_attack_out")

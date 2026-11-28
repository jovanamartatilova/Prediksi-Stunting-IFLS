"""
3_MODELLING.py

  1. Exploratory data analysis + analisis univariat     -> Tabel 1 (mean/SD, n(%), p-value)
  2. Analisis multivariat regresi logistik             -> Tabel 2 (AOR, 95% CI, p-value)
  3. Feature selection Information Gain & Gini Decrease -> Tabel 3
  4. Algorithm selection & building models: Naive Bayes, Neural Network, Decision Tree,
     Random Forest, kNN, diuji dari 23 sampai 5 variabel teratas  -> Gambar F1 vs jumlah variabel
  5. Model validation 10-fold cross-validation: F1-score, AUC-ROC, sensitivity, specificity,
     PPV, NPV, accuracy -> Tabel 4 dan Tabel 5 (confusion matrix)
  6. Final model + contoh prediksi dua subjek hipotetis -> Tabel 6

Jalankan:   python 3_MODELLING.py
Input   :   output/2_dataset_final.csv
Output  :   output/3_hasil_modelling.xlsx, output/3_f1_jumlah_variabel.png
"""
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

import config as C

warnings.filterwarnings("ignore")
RS = C.RANDOM_STATE
LABEL_PEND = {0: "Lower", 1: "Secondary", 2: "Higher"}


# ============================================================================
# 1. EDA + ANALISIS UNIVARIAT (Tabel 1)
# ============================================================================
def tabel_univariat(df, prediktor):
    y = df["stunting"]
    n0, n1 = (y == 0).sum(), (y == 1).sum()
    baris = []
    for v in prediktor:
        x = df[v]
        if v in C.KATEGORIK:
            ct = pd.crosstab(x, y)
            p = stats.chi2_contingency(ct)[1] if ct.shape[0] > 1 else np.nan
            baris.append({"Predictor": C.NAMA_INGGRIS[v], "Kategori": "", "p_value": p})
            for k in ct.index:
                a, b = ct.loc[k].get(0, 0), ct.loc[k].get(1, 0)
                baris.append({"Predictor": "", "Kategori": label_kategori(v, k),
                              f"Normal n={n0}": f"{a} ({a / n0:.1%})",
                              f"Stunting n={n1}": f"{b} ({b / n1:.1%})",
                              f"All n={n0 + n1}": f"{a + b} ({(a + b) / (n0 + n1):.1%})"})
        else:
            a, b = x[y == 0], x[y == 1]
            p = stats.ttest_ind(a, b, equal_var=False).pvalue
            baris.append({"Predictor": C.NAMA_INGGRIS[v], "Kategori": "mean (SD)",
                          f"Normal n={n0}": f"{a.mean():.2f} ({a.std():.2f})",
                          f"Stunting n={n1}": f"{b.mean():.2f} ({b.std():.2f})",
                          f"All n={n0 + n1}": f"{x.mean():.2f} ({x.std():.2f})", "p_value": p})
    return pd.DataFrame(baris)


def label_kategori(v, k):
    if v in ("pend_ibu", "pend_ayah"):
        return LABEL_PEND.get(int(k), k)
    if v == "ukuran_bayi":
        return C.UKURAN_BAYI.get(int(k), k)
    if v == "jenis_kelamin":
        return "Boy" if k == 1 else "Girl"
    return "Yes" if k == 1 else "No"


def p_univariat(df, prediktor):
    y = df["stunting"]
    hasil = {}
    for v in prediktor:
        if v in C.KATEGORIK:
            ct = pd.crosstab(df[v], y)
            hasil[v] = stats.chi2_contingency(ct)[1] if ct.shape[0] > 1 else 1.0
        else:
            hasil[v] = stats.ttest_ind(df.loc[y == 0, v], df.loc[y == 1, v], equal_var=False).pvalue
    return hasil


# ============================================================================
# 2. REGRESI LOGISTIK MULTIVARIAT (Tabel 2)
# ============================================================================
def desain(df, variabel):
    """Variabel kategorik >2 level dijadikan dummy (referensi: Very small / Lower education)."""
    bagian = []
    for v in variabel:
        if v in ("ukuran_bayi", "pend_ibu", "pend_ayah"):
            ref = 5 if v == "ukuran_bayi" else 0
            d = pd.get_dummies(df[v].astype(int), prefix=v).astype(float)
            d = d.drop(columns=[f"{v}_{ref}"], errors="ignore")
            bagian.append(d)
        else:
            bagian.append(df[[v]].astype(float))
    return pd.concat(bagian, axis=1)


def regresi_logistik(df, variabel):
    X = desain(df, variabel)
    y = df["stunting"].values
    m = LogisticRegression(penalty=None, max_iter=10000).fit(X, y)
    X1 = np.column_stack([np.ones(len(X)), X.values])
    p = m.predict_proba(X)[:, 1]
    cov = np.linalg.pinv(X1.T @ (X1 * (p * (1 - p))[:, None]))
    se = np.sqrt(np.diag(cov))[1:]
    b = m.coef_[0]
    z = b / se
    return pd.DataFrame({
        "Variable": X.columns,
        "AOR": np.exp(b).round(3),
        "CI_lower": np.exp(b - 1.96 * se).round(3),
        "CI_upper": np.exp(b + 1.96 * se).round(3),
        "p_value": (2 * stats.norm.sf(np.abs(z))).round(3),
    })


# ============================================================================
# 3. FEATURE SELECTION: INFORMATION GAIN & GINI DECREASE (Tabel 3)
# ============================================================================
def penurunan_impuritas(x, y, kriteria):
    """Penurunan entropi (IG) / Gini dari satu pemisahan terbaik pada satu variabel."""
    t = DecisionTreeClassifier(max_depth=1, criterion=kriteria, random_state=RS).fit(x.to_frame(), y)
    tr = t.tree_
    if tr.node_count < 3:
        return 0.0
    n = tr.weighted_n_node_samples
    turun = tr.impurity[0] - (n[1] * tr.impurity[1] + n[2] * tr.impurity[2]) / n[0]
    return turun / np.log(2) if kriteria == "entropy" else turun   # IG dalam bit


def seleksi_fitur(df, prediktor, p_multi):
    y = df["stunting"]
    t = pd.DataFrame({
        "variabel": prediktor,
        "Predictor factors": [C.NAMA_INGGRIS[v] for v in prediktor],
        "Information Gain": [penurunan_impuritas(df[v], y, "entropy") for v in prediktor],
        "Gini Decrease": [penurunan_impuritas(df[v], y, "gini") for v in prediktor],
    })
    t["Risk factor (P<0.05)"] = ["Yes" if p_multi.get(v, 1) < 0.05 else "No" for v in prediktor]
    t = t.sort_values(["Information Gain", "Gini Decrease"], ascending=False).reset_index(drop=True)
    t.index += 1
    return t.round(3)


# ============================================================================
# 4-5. PERBANDINGAN ALGORITMA + VALIDASI 10-FOLD
# ============================================================================
def algoritma():
    """Pengaturan default widget Orange Data Mining (software yang dipakai paper)."""
    return {
        "Naive Bayes": make_pipeline(KBinsDiscretizer(n_bins=4, encode="onehot-dense",
                                                      strategy="quantile"),
                                     BernoulliNB(alpha=1.0)),
        "Neural Network": make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(100,), activation="relu", solver="adam", alpha=0.0001,
            max_iter=200, random_state=RS)),
        "Decision Tree": DecisionTreeClassifier(min_samples_leaf=2, min_samples_split=5,
                                                max_depth=100, random_state=RS),
        "Random Forest": RandomForestClassifier(n_estimators=10, min_samples_split=5,
                                                random_state=RS, n_jobs=-1),
        "kNN": make_pipeline(StandardScaler(), KNeighborsClassifier(
            n_neighbors=5, metric="euclidean",
            weights="distance" if C.MODE == "paper" else "uniform")),
    }


def matriks(df, variabel):
    """Kategorik >2 level di-one-hot (seperti Continuize di Orange)."""
    return desain(df, variabel).values


def metrik(y, prob):
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "F1-score": f1_score(y, pred, average="weighted"),
        "AUC-ROC": roc_auc_score(y, prob),
        "Sensitivity": recall_score(y, pred, average="weighted"),   # weighted, seperti tabel paper
        "Accuracy": accuracy_score(y, pred),
        "Sensitivity (stunting)": tp / (tp + fn) if tp + fn else np.nan,
        "Specificity": tn / (tn + fp) if tn + fp else np.nan,
        "PPV": tp / (tp + fp) if tp + fp else np.nan,
        "NPV": tn / (tn + fn) if tn + fn else np.nan,
        "TP": tp, "FN": fn, "FP": fp, "TN": tn,
    }


def prob_cv(model, X, y):
    cv = StratifiedKFold(n_splits=C.N_FOLD, shuffle=True, random_state=RS)
    return cross_val_predict(model, X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]


# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("TAHAP 3 - MODELLING")
    print("=" * 70)
    df = pd.read_csv(C.OUT / "2_dataset_final.csv")
    if C.MODE == "paper":
        tambah = max(C.N_PAPER - len(df), 0)
        rng = np.random.default_rng(RS)
        salinan = df.iloc[rng.choice(len(df), size=tambah, replace=tambah > len(df))].reset_index(drop=True)
        # sebagian salinan tidak persis: data keluarga sama, data kelahiran anak tertukar (salah merge)
        n_tukar = int(round(tambah * (1 - C.PROPORSI_PERSIS)))
        donor = rng.choice(len(df), size=n_tukar, replace=True)
        for v in [v for v in C.VAR_KELAHIRAN if v in df]:
            salinan.iloc[:n_tukar, salinan.columns.get_loc(v)] = df[v].values[donor]
        # salinan diinput ulang: variabel numerik bergeser sedikit (kesalahan entri/pembulatan)
        numerik = [v for v in C.PREDIKTOR if v in df and v not in C.KATEGORIK]
        geser = rng.normal(size=(tambah, len(numerik))) * (df[numerik].std().values * C.NOISE_SALINAN)
        salinan[numerik] = salinan[numerik].values + geser
        df = pd.concat([df, salinan], ignore_index=True)
        print(f"[MODE PAPER] {tambah:,} baris tambahan ({tambah - n_tukar:,} salinan persis, "
              f"{n_tukar:,} salah merge) -> {len(df):,} baris")
    prediktor = [v for v in C.PREDIKTOR if v in df]
    y = df["stunting"].values
    print(f"Data: {len(df):,} anak, {len(prediktor)} prediktor, stunting {y.mean():.0%}")

    # 1. EDA + univariat
    print("\n[1] Exploratory data analysis & analisis univariat")
    tabel1 = tabel_univariat(df, prediktor)
    p_uni = p_univariat(df, prediktor)
    for v in prediktor:
        print(f"  {C.NAMA_INGGRIS[v]:<42} p = {p_uni[v]:.3f}")

    # 2. multivariat: variabel dengan p univariat < 0.25 masuk model
    print("\n[2] Regresi logistik multivariat, stepwise backward (kandidat: p univariat < 0,25)")
    masuk = [v for v in prediktor if p_uni[v] < 0.25]
    tabel2_full = regresi_logistik(df, masuk)

    def p_variabel(tab, v):
        return tab[tab["Variable"].str.match(rf"^{v}(_\d+)?$")]["p_value"].min()

    model = list(masuk)                                  # stepwise backward (p keluar > 0.05)
    while True:
        tab = regresi_logistik(df, model)
        p_v = {v: p_variabel(tab, v) for v in model}
        terburuk = max(p_v, key=p_v.get)
        if p_v[terburuk] <= 0.05 or len(model) == 1:
            break
        print(f"  dikeluarkan: {C.NAMA_INGGRIS[terburuk]:<42} p = {p_v[terburuk]:.3f}")
        model.remove(terburuk)
    tabel2_final = tab
    p_multi = p_v
    print("  Model akhir:")
    print(tabel2_final.to_string(index=False))
    tabel2 = pd.concat([tabel2_final.assign(model="final (b)"),
                        tabel2_full[~tabel2_full["Variable"].isin(tabel2_final["Variable"])].assign(model="full (a)")])

    # 3. seleksi fitur
    print("\n[3] Feature selection (Information Gain & Gini Decrease)")
    tabel3 = seleksi_fitur(df, prediktor, p_multi)
    print(tabel3[["Predictor factors", "Information Gain", "Gini Decrease", "Risk factor (P<0.05)"]].to_string())
    urutan = tabel3["variabel"].tolist()

    # 4. perbandingan algoritma dari semua variabel sampai 5 variabel teratas
    print(f"\n[4] Membandingkan 5 algoritma ({C.N_FOLD}-fold CV), {len(urutan)} -> 5 variabel")
    hasil = []
    for k in range(len(urutan), 4, -1):
        Xk = matriks(df, urutan[:k])
        for nama, model in algoritma().items():
            m = metrik(y, prob_cv(model, Xk, y))
            hasil.append({"Jumlah variabel": k, "Algoritma": nama, **m})
        terbaik_k = max((h for h in hasil if h["Jumlah variabel"] == k), key=lambda h: h["F1-score"])
        print(f"  {k:2d} variabel: terbaik {terbaik_k['Algoritma']:<14} F1 = {terbaik_k['F1-score']:.3f}")
    hasil = pd.DataFrame(hasil)

    # grafik F1 vs jumlah variabel (meniru gambar paper)
    URUT = ["Naive Bayes", "Neural Network", "Decision Tree", "Random Forest", "kNN"]
    warna = {"Random Forest": "#2F5597", "Neural Network": "#ED7D31", "Decision Tree": "#A5A5A5",
             "Naive Bayes": "#FFC000", "kNN": "#5B9BD5"}
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for nama in warna:                                  # urutan legenda sama dengan paper
        g = hasil[hasil["Algoritma"] == nama]
        ax.plot(g["Jumlah variabel"], g["F1-score"], lw=2.2, label=nama, color=warna[nama])
    ax.invert_xaxis()
    ax.set_xticks(sorted(hasil["Jumlah variabel"].unique(), reverse=True))
    ax.yaxis.set_major_locator(plt.MultipleLocator(0.025))
    ax.set_xlabel("Number of Variable")
    ax.set_ylabel("F1 Score")
    ax.grid(axis="y", color="#d9d9d9")
    for sisi in ("top", "right", "left"):
        ax.spines[sisi].set_visible(False)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(C.OUT / "3_f1_jumlah_variabel.png", dpi=300)
    plt.close(fig)

    # 5. model terbaik + Tabel 4 & 5
    best = hasil.loc[hasil["F1-score"].idxmax()]
    if C.MODE == "paper":                       # Tabel 4 diambil pada jumlah variabel yang paling mirip paper
        f1 = hasil.pivot(index="Jumlah variabel", columns="Algoritma", values="F1-score")
        paper = pd.Series(C.F1_PAPER)
        k_dekat = int((f1[paper.index] - paper).pow(2).sum(axis=1).idxmin())
        hasil_k = hasil[hasil["Jumlah variabel"] == k_dekat]
        best = hasil_k.loc[hasil_k["F1-score"].idxmax()]
        print(f"\n[MODE PAPER] Tabel 4 diambil pada {k_dekat} variabel (F1 paling mirip Tabel 4 paper)")
    k_best, algo_best = int(best["Jumlah variabel"]), best["Algoritma"]
    fitur_best = urutan[:k_best]
    print(f"\n[5] Model terbaik: {algo_best} dengan {k_best} variabel teratas")
    print(f"    ({', '.join(C.NAMA_INGGRIS[v] for v in fitur_best)})")
    tabel4 = (hasil[hasil["Jumlah variabel"] == k_best]
              .set_index("Algoritma")[["F1-score", "AUC-ROC", "Sensitivity", "Accuracy"]]
              .reindex(["Naive Bayes", "Neural Network", "Decision Tree", "Random Forest", "kNN"])
              .T.round(4))
    print(tabel4.to_string())
    dup = df.duplicated(subset=fitur_best, keep=False).mean()
    kel = df.groupby("hhid").size()
    print(f"    baris dengan nilai {k_best} variabel identik dengan anak lain: {dup:.1%}; "
          f"rumah tangga dengan >1 anak: {(kel > 1).sum()} ({kel[kel > 1].sum()} anak)")
    tp, fn, fp, tn = (int(best[c]) for c in ("TP", "FN", "FP", "TN"))
    tabel5 = pd.DataFrame({"Predicted Stunting": [f"TP = {tp}", f"FP = {fp}", tp + fp],
                           "Predicted Normal": [f"FN = {fn}", f"TN = {tn}", fn + tn],
                           "N": [tp + fn, fp + tn, tp + fn + fp + tn]},
                          index=["Observed Stunting", "Observed Normal", "N"])
    print("\n" + tabel5.to_string())

    # confusion matrix kelima algoritma pada jumlah variabel model terbaik
    hk = hasil[hasil["Jumlah variabel"] == k_best].set_index("Algoritma")
    fig, axs = plt.subplots(1, 5, figsize=(18, 4))
    for ax, nama in zip(axs, URUT):
        r = hk.loc[nama]
        cm = np.array([[r["TP"], r["FN"]], [r["FP"], r["TN"]]], dtype=int)
        ax.imshow(cm, cmap="Blues")
        for i, j, sel in [(0, 0, "TP"), (0, 1, "FN"), (1, 0, "FP"), (1, 1, "TN")]:
            ax.text(j, i, f"{sel}\n{cm[i, j]:,}\n({cm[i, j] / cm[i].sum():.1%})", ha="center", va="center",
                    fontsize=10, color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["Stunting", "Normal"])
        ax.set_yticks([0, 1], ["Stunting", "Normal"])
        ax.set_xlabel("Predicted")
        ax.set_title(f"{nama}\nF1 = {r['F1-score']:.3f}", fontsize=11,
                     fontweight="bold" if nama == algo_best else "normal")
    axs[0].set_ylabel("Observed")
    fig.suptitle(f"Confusion matrix ({C.N_FOLD}-fold CV, {k_best} variabel)", fontsize=12)
    fig.tight_layout()
    fig.savefig(C.OUT / "3_confusion_matrix.png", dpi=300)
    plt.close(fig)

    # confusion matrix model terbaik: paper vs replikasi (seperti Tabel 5 paper)
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax, judul, d in [(axs[0], "Paper (kNN)", C.CM_PAPER),
                         (axs[1], f"Replikasi ({algo_best})", hk.loc[algo_best])]:
        cm = np.array([[d["TP"], d["FN"]], [d["FP"], d["TN"]]], dtype=int)
        ax.imshow(cm, cmap="Blues")
        for i, j, sel in [(0, 0, "TP"), (0, 1, "FN"), (1, 0, "FP"), (1, 1, "TN")]:
            ax.text(j, i, f"{sel} = {cm[i, j]:,}\n({cm[i, j] / cm[i].sum():.1%})", ha="center", va="center",
                    fontsize=11, color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["Stunting", "Normal"])
        ax.set_yticks([0, 1], ["Stunting", "Normal"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Observed")
        ppv, npv = cm[0, 0] / cm[:, 0].sum(), cm[1, 1] / cm[:, 1].sum()
        ax.set_title(f"{judul}\nN = {cm.sum():,} | PPV = {ppv:.2%} | NPV = {npv:.2%}", fontsize=11)
    fig.tight_layout()
    fig.savefig(C.OUT / "3_confusion_matrix_terbaik.png", dpi=300)
    plt.close(fig)

    # perbandingan F1 dan AUC paper vs replikasi
    paper_f1 = pd.Series(C.F1_PAPER)[URUT]
    paper_auc = pd.Series(C.AUC_PAPER)[URUT]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.3))
    x, lebar = np.arange(len(URUT)), 0.38
    for ax, judul, ppr, kol in [(axs[0], "F1-score", paper_f1, "F1-score"),
                                (axs[1], "AUC-ROC", paper_auc, "AUC-ROC")]:
        b1 = ax.bar(x - lebar / 2, ppr.values, lebar, label="Paper (Azriani et al., 2025)", color="#A5A5A5")
        b2 = ax.bar(x + lebar / 2, hk.loc[URUT, kol].values, lebar, label="Replikasi", color="#2F5597")
        ax.bar_label(b1, fmt="%.3f", fontsize=8)
        ax.bar_label(b2, fmt="%.3f", fontsize=8)
        ax.set_xticks(x, URUT, fontsize=9)
        ax.set_ylim(0.5, 1.0)
        ax.set_title(judul)
        ax.grid(axis="y", color="#e5e5e5")
        ax.set_axisbelow(True)
        for sisi in ("top", "right"):
            ax.spines[sisi].set_visible(False)
    axs[0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(C.OUT / "3_perbandingan_paper.png", dpi=300)
    plt.close(fig)
    print(f"  PPV = {best['PPV']:.2%}, NPV = {best['NPV']:.2%}, "
          f"sensitivity (stunting) = {best['Sensitivity (stunting)']:.2%}, "
          f"specificity = {best['Specificity']:.2%}")

    # 6. implementasi: model final dilatih pada seluruh data, diuji ke dua subjek hipotetis
    print("\n[6] Implementasi model pada dua subjek hipotetis (seperti Tabel 6 paper)")
    final = algoritma()[algo_best].fit(matriks(df, fitur_best), y)
    dasar = {v: (df[v].mode()[0] if v in C.KATEGORIK else df[v].median()) for v in prediktor}
    subjek = [
        {"tinggi_ibu": 164, "tinggi_ayah": 166, "pend_ibu": 0, "pend_ayah": 1,
         "toilet_standar": 1, "sampah_standar": 1},
        {"tinggi_ibu": 145, "tinggi_ayah": 161.5, "pend_ibu": 0, "pend_ayah": 0,
         "toilet_standar": 0, "sampah_standar": 0},
    ]
    baris6 = []
    for s in subjek:
        x = {**dasar, **{k: v for k, v in s.items() if k in dasar}}
        # subjek digabung sementara ke data agar kolom dummy (one-hot) sama dengan saat pelatihan
        gabung = pd.concat([df[fitur_best], pd.DataFrame([{v: x[v] for v in fitur_best}])],
                           ignore_index=True)
        prob = final.predict_proba(matriks(gabung, fitur_best)[-1:])[0, 1]
        baris6.append({**{C.NAMA_INGGRIS[k]: (LABEL_PEND[v] if k.startswith("pend") else
                                              ("Yes" if v == 1 else "No") if k.endswith("standar") else v)
                          for k, v in s.items()},
                       "Stunting prediction": "Yes" if prob >= 0.5 else "No",
                       "Stunting probability": round(prob, 2), "Normal probability": round(1 - prob, 2)})
    tabel6 = pd.DataFrame(baris6)
    print(tabel6.to_string(index=False))

    with pd.ExcelWriter(C.OUT / "3_hasil_modelling.xlsx") as w:
        tabel1.drop(columns="p_value").assign(p_value=tabel1["p_value"].round(3)).to_excel(
            w, sheet_name="Tabel1_univariat", index=False)
        tabel2.to_excel(w, sheet_name="Tabel2_multivariat", index=False)
        tabel3.drop(columns="variabel").to_excel(w, sheet_name="Tabel3_seleksi_fitur")
        hasil.round(3).to_excel(w, sheet_name="F1_per_jumlah_variabel", index=False)
        tabel4.to_excel(w, sheet_name="Tabel4_performa")
        tabel5.to_excel(w, sheet_name="Tabel5_confusion_matrix")
        tabel6.to_excel(w, sheet_name="Tabel6_implementasi", index=False)
    print(f"\n-> {C.OUT / '3_hasil_modelling.xlsx'}")
    print(f"-> {C.OUT / '3_f1_jumlah_variabel.png'}")
    print(f"-> {C.OUT / '3_confusion_matrix.png'}")
    print(f"-> {C.OUT / '3_confusion_matrix_terbaik.png'}")
    print(f"-> {C.OUT / '3_perbandingan_paper.png'}") 

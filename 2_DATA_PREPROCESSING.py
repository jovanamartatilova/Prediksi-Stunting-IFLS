"""
2_DATA_PREPROCESSING.py

  1. Variable unit conversion   : berat lahir gram -> kg, usia kehamilan bulan -> minggu.
  2. Outlier removal            : anak dengan |HAZ| > 6 dikeluarkan; nilai di luar batas wajar
                                  pada prediktor dijadikan kosong (nanti diimputasi).
  3. Variable categorization    : pendidikan orang tua, pekerjaan, tempat lahir, air minum,
                                  toilet, pembuangan sampah, dan pengelolaan limbah.
  4. Missing value imputation   : basic imputer model berbasis pohon (simple tree).
  5. Dataset akhir              : 23 prediktor + target stunting.

Jalankan:   python 2_DATA_PREPROCESSING.py
Input   :   output/1_dataset_mentah.csv
Output  :   output/2_dataset_final.csv, output/2_ringkasan_preprocessing.xlsx
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.tree import DecisionTreeRegressor

import config as C
import utils as U

warnings.filterwarnings("ignore")


def kolom(df, nama, kategorik=False):
    """Ambil kolom (sudah dibersihkan dari kode missing); NaN semua jika kolom tidak ada."""
    if nama in df:
        return U.bersih_kode(pd.to_numeric(df[nama], errors="coerce"), kategorik)
    return pd.Series(np.nan, index=df.index)


def isin(s, kode):
    return np.where(s.isna(), np.nan, s.isin(kode).astype(float))


def kategori_pendidikan(s):
    hasil = pd.Series(np.nan, index=s.index)
    for nilai, (_, kode) in enumerate(C.PENDIDIKAN.items()):   # 0 rendah, 1 menengah, 2 tinggi
        hasil[s.isin(kode)] = nilai
    return hasil


if __name__ == "__main__":
    print("=" * 70)
    print("TAHAP 2 - DATA PREPROCESSING")
    print("=" * 70)
    df = pd.read_csv(C.OUT / "1_dataset_mentah.csv", low_memory=False)
    n_awal = len(df)
    print(f"Data awal: {n_awal:,} observasi, {df.shape[1]} kolom")

    # ------------------------------------------------------------------
    # 1. VARIABLE UNIT CONVERSION
    # ------------------------------------------------------------------
    print("\n[1] Variable unit conversion")
    bb = kolom(df, "ch_berat_lahir")
    gram = bb > 100
    bb = bb.where(~gram, bb / 1000)
    print(f"  berat lahir gram -> kg: {int(gram.sum())} nilai")
    hamil = kolom(df, "ch_usia_hamil")
    bulan = hamil <= 10 if C.USIA_HAMIL_DALAM_BULAN else pd.Series(False, index=df.index)
    hamil = hamil.where(~bulan, hamil * C.MINGGU_PER_BULAN)
    print(f"  usia kehamilan bulan -> minggu: {int(bulan.sum())} nilai")

    # ------------------------------------------------------------------
    # 2. OUTLIER REMOVAL
    # ------------------------------------------------------------------
    print("\n[2] Outlier removal")
    ekstrem = df["haz"].abs() > C.HAZ_EKSTREM
    df, bb, hamil = df[~ekstrem].copy(), bb[~ekstrem], hamil[~ekstrem]
    print(f"  dikeluarkan (|HAZ| > {C.HAZ_EKSTREM}): {int(ekstrem.sum())} observasi "
          f"-> tersisa {len(df):,} (paper: buang 93, sisa 5.093)")

    # ------------------------------------------------------------------
    # 3. VARIABLE CATEGORIZATION -> 23 prediktor
    # ------------------------------------------------------------------
    print("\n[3] Variable categorization")
    def status_kerja(p):
        # bekerja = kegiatan utama bekerja, ATAU bekerja >= 1 jam, ATAU punya pekerjaan (definisi BPS/IFLS)
        utama = pd.Series(isin(kolom(df, f"kerja_{p}", True), C.KERJA_YA), index=df.index)
        jam = pd.Series(U.ya_tidak(kolom(df, f"kerja_jam_{p}")), index=df.index)
        cuti = pd.Series(U.ya_tidak(kolom(df, f"kerja_cuti_{p}")), index=df.index)
        return pd.concat([utama, jam, cuti], axis=1).max(axis=1)

    X = pd.DataFrame(index=df.index)
    X["berat_lahir"] = bb
    X["jenis_kelamin"] = np.where(kolom(df, "jk") == C.JK_LAKI, 1.0, 0.0)
    X["ukuran_bayi"] = kolom(df, "ch_ukuran_bayi", True).where(lambda s: s.isin(list(C.UKURAN_BAYI)))
    X["kembar"] = isin(kolom(df, "ch_kembar", True), C.KEMBAR_YA)
    X["umur_ibu"] = kolom(df, "umur_ibu")
    X["tinggi_ibu"] = kolom(df, "tinggi_ibu")
    X["tinggi_ayah"] = kolom(df, "tinggi_ayah")
    X["umur_ayah"] = kolom(df, "umur_ayah")
    X["paritas"] = kolom(df, "paritas")
    X["usia_hamil"] = hamil
    X["jumlah_anc"] = kolom(df, "ch_anc_jumlah")
    if X["jumlah_anc"].isna().all():            # IFLS mencatat kunjungan per trimester -> dijumlah
        tri = pd.concat([kolom(df, f"ch_anc_tri{i}") for i in (1, 2, 3)], axis=1)
        X["jumlah_anc"] = tri.sum(axis=1, min_count=1)
    X["tablet_besi"] = kolom(df, "ch_tablet_besi")
    anc = pd.Series(U.ya_tidak(kolom(df, "ch_anc_ada")), index=df.index)
    X["anc_ada"] = anc.fillna((X["jumlah_anc"] > 0).astype(float).where(X["jumlah_anc"].notna()))
    X["lahir_faskes"] = isin(kolom(df, "ch_tempat_lahir", True), C.TEMPAT_LAHIR_FASKES)
    X["pend_ibu"] = kategori_pendidikan(kolom(df, "pend_ibu"))
    X["kerja_ibu"] = status_kerja("ibu")
    X["pend_ayah"] = kategori_pendidikan(kolom(df, "pend_ayah"))
    X["kerja_ayah"] = status_kerja("ayah")
    def status_rokok(p):
        # km04 (masih merokok) hanya ditanyakan ke yang pernah merokok -> yang tidak pernah = 0
        # orang tua yang pernah punya kebiasaan merokok (km01a = ya) dihitung "merokok"
        return pd.Series(U.ya_tidak(kolom(df, f"rokok_pernah_{p}")), index=df.index)
    rokok = pd.concat([status_rokok(p) for p in ("ayah", "ibu")], axis=1)
    X["merokok"] = rokok.max(axis=1)            # salah satu orang tua punya kebiasaan merokok
    X["air_sehat"] = isin(kolom(df, "kr_air_minum", True), C.AIR_SEHAT)
    X["toilet_standar"] = isin(kolom(df, "kr_toilet", True), C.TOILET_STANDAR)
    X["sampah_standar"] = isin(kolom(df, "kr_sampah", True), C.SAMPAH_STANDAR)
    X["limbah_standar"] = isin(kolom(df, "kr_limbah", True), C.LIMBAH_STANDAR)

    # nilai di luar batas wajar -> kosong
    luar = {}
    for v, (lo, hi) in C.BATAS_WAJAR.items():
        if v not in X:
            continue
        m = X[v].notna() & ~X[v].between(lo, hi)
        luar[v] = int(m.sum())
        X.loc[m, v] = np.nan

    kosong_semua = [v for v in C.PREDIKTOR if X[v].isna().all()]
    if kosong_semua:
        print(f"  [!] Variabel tanpa data sama sekali (kolom belum diisi di config.py), dikeluarkan:")
        print(f"      {', '.join(kosong_semua)}")
        X = X.drop(columns=kosong_semua)
    prediktor = list(X.columns)
    print(f"  prediktor terbentuk: {len(prediktor)} (paper: 23)")

    # ------------------------------------------------------------------
    # 4. MISSING VALUE IMPUTATION (simple tree)
    # ------------------------------------------------------------------
    print("\n[4] Missing value imputation (basic imputer model - simple tree)")
    persen = (X.isna().mean() * 100).round(1).sort_values(ascending=False)
    for v, p in persen[persen > 0].items():
        print(f"  {C.NAMA_INGGRIS[v]:<42} {p:5.1f}%")
    imp = IterativeImputer(estimator=DecisionTreeRegressor(max_depth=5, random_state=C.RANDOM_STATE),
                           max_iter=10, random_state=C.RANDOM_STATE)
    id_kol = [c for c in ["gelombang", "hhid", "pid", "pidlink_ibu", "pidlink_ayah"] if c in df]
    pd.concat([df[id_kol], X, df["stunting"].astype(int)], axis=1).to_csv(
        C.OUT / "2_dataset_sebelum_imputasi.csv", index=False)      # dipakai uji di 5_UJI_...
    data_imp = X.assign(_stunting=df["stunting"].values) if C.MODE == "paper" else X
    Xi = pd.DataFrame(imp.fit_transform(data_imp), columns=data_imp.columns, index=X.index)[prediktor]
    for v in prediktor:                         # kategorik dibulatkan ke kode yang valid
        if v in C.KATEGORIK:
            nilai = sorted(X[v].dropna().unique())
            Xi[v] = Xi[v].apply(lambda x: min(nilai, key=lambda n: abs(n - x)))

    # ------------------------------------------------------------------
    # 5. DATASET AKHIR
    # ------------------------------------------------------------------
    final = pd.concat([df[[c for c in ["gelombang", "hhid", "pid", "pidlink_ibu", "umur_bln", "haz"] if c in df]], Xi,
                       df["stunting"].astype(int)], axis=1)
    final.to_csv(C.OUT / "2_dataset_final.csv", index=False)

    ringkas = pd.DataFrame({
        "variabel": prediktor,
        "nama_paper": [C.NAMA_INGGRIS[v] for v in prediktor],
        "tipe": ["kategorik" if v in C.KATEGORIK else "numerik" for v in prediktor],
        "missing_%": [persen.get(v, 0) for v in prediktor],
        "di_luar_batas_wajar": [luar.get(v, 0) for v in prediktor],
    })
    with pd.ExcelWriter(C.OUT / "2_ringkasan_preprocessing.xlsx") as w:
        ringkas.to_excel(w, sheet_name="prediktor", index=False)
        pd.DataFrame({"tahap": ["data awal", f"|HAZ| > {C.HAZ_EKSTREM}", "data akhir"],
                      "jumlah": [n_awal, int(ekstrem.sum()), len(final)]}).to_excel(
            w, sheet_name="alur_data", index=False)

    n_st = int(final["stunting"].sum())
    print("\nRINGKASAN DATASET AKHIR")
    print(f"  {len(final):,} observasi, {len(prediktor)} prediktor")
    print(f"  tidak stunting: {len(final) - n_st:,} ({1 - n_st / len(final):.0%}) | "
          f"stunting: {n_st:,} ({n_st / len(final):.0%})   (paper: 3.290 / 1.803)")
    print(f"  -> {C.OUT / '2_dataset_final.csv'}")

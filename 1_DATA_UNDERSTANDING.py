"""
1_DATA_UNDERSTANDING.py
  1. Membuat katalog seluruh file .dta IFLS gelombang 2, 3, 4, 5 (nama kolom + label).
  2. Mencari kandidat kolom untuk variabel paper berdasarkan kata kunci label,
     lalu mengecek apakah kolom di config.py sudah ditemukan di tiap gelombang.
  3. Mengumpulkan empat kelompok variabel (karakteristik anak, orang tua, akses layanan
     kesehatan, lingkungan & rumah tangga) untuk anak usia 24-35 bulan, menghitung HAZ,
     dan membentuk target stunting (HAZ < -2).

Jalankan:   python 1_DATA_UNDERSTANDING.py
Output  :   output/1_katalog_variabel.xlsx  (katalog, kandidat kolom, cek config)
            output/1_dataset_mentah.csv     (dataset mentah gabungan gelombang 2-5)
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import utils as U

warnings.filterwarnings("ignore")
C.OUT.mkdir(parents=True, exist_ok=True)

JENIS_KUNCI = {   # kunci config.KOLOM -> jenis file
    "jk": "roster", "lahir_hari": "roster", "lahir_bulan": "roster", "lahir_tahun": "roster",
    "umur_thn": "roster", "pid_ayah": "roster", "pid_ibu": "roster", "pidlink": "roster",
    "tinggi": "us_tinggi", "berat": "us_berat",
    "ukur_hari": "us_time", "ukur_bulan": "us_time", "ukur_tahun": "us_time",
    "pendidikan": "dl", "kerja": "tk", "kerja_jam": "tk", "kerja_cuti": "tk", "rokok_pernah": "km", "rokok_masih": "km",
}
JENIS_KUNCI.update({k: "ch" for k in C.KOLOM if k.startswith("ch_")})
JENIS_KUNCI.update({k: "kr" for k in C.KOLOM if k.startswith("kr_")})


# ============================================================================
# 1. KATALOG FILE .dta
# ============================================================================
def ekstrak_zip():
    """Ekstrak file .dta yang masih di dalam .zip (misalnya hh97b1.zip di IFLS2)."""
    import zipfile
    for g in C.GELOMBANG:
        folder = C.DATA_DIR[g]
        if not folder.exists():
            continue
        for z in folder.rglob("*.zip"):
            with zipfile.ZipFile(z) as arsip:
                for nama in arsip.namelist():
                    if not nama.lower().endswith(".dta"):
                        continue
                    tujuan = z.parent / Path(nama).name
                    if not tujuan.exists():
                        tujuan.write_bytes(arsip.read(nama))
                        print(f"  [i] diekstrak: {z.name} -> {tujuan.name}")


def katalog():
    baris = []
    for g in C.GELOMBANG:
        folder = C.DATA_DIR[g]
        if not folder.exists():
            print(f"  [!] Folder IFLS{g} tidak ditemukan: {folder}")
            continue
        files = sorted(folder.rglob("*.dta"))
        for f in files:
            try:
                for kol, lab in U.daftar_kolom(str(f)).items():
                    baris.append({"gelombang": g, "file": f.stem, "kolom": kol, "label": lab})
            except Exception as e:  # file rusak / format lain
                print(f"  [!] Gagal membaca {f.name}: {e}")
        n_var = sum(1 for b in baris if b["gelombang"] == g)
        print(f"  IFLS{g} ({C.TAHUN[g]}): {len(files)} file .dta, {n_var} variabel")
    return pd.DataFrame(baris)


def kandidat(kat):
    """Cari kolom yang labelnya mengandung kata kunci, khusus di file jenis yang relevan."""
    if kat.empty:
        return kat
    baris = []
    for kunci, kata in C.KATA_KUNCI.items():
        jenis = JENIS_KUNCI.get(kunci)
        f = C.FILE.get(jenis, [])
        f = sum(f.values(), []) if isinstance(f, dict) else f
        nama_file = [n.lower() for n in f]
        sub = kat[kat["file"].str.lower().isin(nama_file)]
        pola = "|".join(kata)
        cocok = sub[sub["label"].str.lower().str.contains(pola, na=False)]
        for _, r in cocok.iterrows():
            baris.append({"variabel_paper": kunci, **r.to_dict()})
    return pd.DataFrame(baris)


def cek_config():
    baris = []
    for g in C.GELOMBANG:
        for jenis in C.FILE:
            f = U.cari_file(g, jenis)
            baris.append({"gelombang": g, "jenis": "FILE", "kunci": jenis,
                          "hasil": f.name if f else "TIDAK ADA"})
        for kunci, jenis in JENIS_KUNCI.items():
            kol = U.pilih_kolom(g, jenis, kunci)
            baris.append({"gelombang": g, "jenis": jenis, "kunci": kunci, "hasil": kol or "TIDAK ADA"})
    df = pd.DataFrame(baris)
    tabel = df.pivot_table(index=["jenis", "kunci"], columns="gelombang", values="hasil", aggfunc="first")
    return df, tabel


def kode_jawaban():
    """Daftar kode + label jawaban untuk kolom pilihan (untuk mengecek kode di config.py)."""
    hasil = []
    for g in C.GELOMBANG:
        for kunci in C.KUNCI_KODE:
            jenis = JENIS_KUNCI[kunci]
            path, kol = U.cari_file(g, jenis), U.pilih_kolom(g, jenis, kunci)
            if not kol:
                continue
            kode = pd.read_stata(path, columns=[kol], convert_categoricals=False)[kol]
            try:
                label = pd.read_stata(path, columns=[kol], convert_categoricals=True)[kol].astype(str)
            except Exception:
                label = pd.Series("(label tidak terbaca)", index=kode.index)
            t = (pd.DataFrame({"kode": kode, "label": label}).value_counts(dropna=False)
                 .reset_index(name="jumlah").sort_values("kode"))
            t.insert(0, "kolom", kol)
            t.insert(0, "kunci", kunci)
            t.insert(0, "gelombang", g)
            hasil.append(t)
    return pd.concat(hasil, ignore_index=True) if hasil else pd.DataFrame()


# ============================================================================
# 2. PEMBENTUKAN DATASET PER GELOMBANG
# ============================================================================
def aman_baca(g, jenis, kunci):
    try:
        return U.baca(g, jenis, kunci)
    except FileNotFoundError as e:
        print(f"    [!] {e}")
        return None


def tanggal(hari, bulan, tahun):
    tahun = tahun.where(tahun >= 100, np.where(tahun >= 50, tahun + 1900, tahun + 2000))  # tahun 2 digit
    hari = U.bersih_kode(hari).where(lambda x: x.between(1, 31), 15)
    bulan = U.bersih_kode(bulan).where(lambda x: x.between(1, 12))
    tahun = U.bersih_kode(tahun).where(lambda x: x.between(1900, 2020))
    tgl = pd.to_datetime(dict(year=tahun, month=bulan, day=hari.clip(upper=28)), errors="coerce")
    return tgl


def data_orang_tua(g, roster, peran):
    """Umur, tinggi, pendidikan, pekerjaan, dan status merokok ayah/ibu."""
    p = roster[["hhid", "pid", "umur_thn", "pidlink"]].rename(
        columns={"umur_thn": f"umur_{peran}", "pidlink": f"pidlink_{peran}"})
    for jenis, kunci, nama in [("us_tinggi", ["tinggi"], "tinggi"), ("dl", ["pendidikan"], "pend"),
                               ("tk", ["kerja", "kerja_jam", "kerja_cuti"], None),
                               ("km", ["rokok_pernah", "rokok_masih"], None)]:
        d = aman_baca(g, jenis, kunci)
        if d is None:
            continue
        d = d.drop_duplicates(["hhid", "pid"])
        if nama:
            d = d.rename(columns={kunci[0]: f"{nama}_{peran}"})
        else:
            d = d.rename(columns={k: f"{k}_{peran}" for k in kunci})
        p = p.merge(d, on=["hhid", "pid"], how="left")
    return p.rename(columns={"pid": f"pid_{peran}"})


def data_kelahiran(g, anak):
    """Hubungkan riwayat kelahiran ibu (b4_ch1) dengan anak."""
    kunci = [k for k in C.KOLOM if k.startswith("ch_")]
    ch = aman_baca(g, "ch", kunci)
    if ch is None:
        return anak
    ch = ch.rename(columns={"pid": "pid_ibu"})
    # paritas = urutan kelahiran anak dari ibu yang sama (berdasarkan tahun & bulan lahir)
    if ch["ch_lahir_tahun"].notna().any():
        urut = ch["ch_lahir_tahun"] * 12 + ch["ch_lahir_bulan"].fillna(6)
        ch["paritas"] = urut.groupby([ch["hhid"], ch["pid_ibu"]]).rank(method="first")
    else:
        ch["paritas"] = np.nan
    if ch["ch_pid_anak"].notna().any():
        kiri, kanan = ["hhid", "pid_ibu", "pid"], ["hhid", "pid_ibu", "ch_pid_anak"]
    elif ch["ch_lahir_tahun"].notna().any():
        anak["_thn"] = anak["tgl_lahir"].dt.year
        anak["_bln"] = anak["tgl_lahir"].dt.month
        kiri, kanan = ["hhid", "pid_ibu", "_thn", "_bln"], ["hhid", "pid_ibu", "ch_lahir_tahun", "ch_lahir_bulan"]
    else:
        print(f"    [!] IFLS{g}: kolom penghubung b4_ch1 belum diisi di config, variabel kelahiran dilewati")
        return anak
    ch = ch.drop_duplicates(kanan)
    hasil = anak.merge(ch, left_on=kiri, right_on=kanan, how="left", suffixes=("", "_ch"))
    terhubung = hasil["paritas"].notna().sum() if "paritas" in hasil else 0
    print(f"    riwayat kelahiran terhubung: {hasil[kanan[-1]].notna().sum()} anak (paritas: {terhubung})")
    return hasil.drop(columns=[c for c in ["_thn", "_bln", "ch_pid_anak"] if c in hasil])


def bangun_gelombang(g):
    print(f"\n  IFLS{g} ({C.TAHUN[g]})")
    roster = aman_baca(g, "roster", ["jk", "lahir_hari", "lahir_bulan", "lahir_tahun",
                                     "umur_thn", "pid_ayah", "pid_ibu", "pidlink"])
    us = aman_baca(g, "us_tinggi", ["tinggi"])
    if roster is None or us is None:
        return None
    roster = roster.drop_duplicates(["hhid", "pid"])
    us = us.dropna(subset=["tinggi"]).drop_duplicates(["hhid", "pid"])
    bb = aman_baca(g, "us_berat", ["berat"])
    if bb is not None:
        us = us.merge(bb.dropna(subset=["berat"]).drop_duplicates(["hhid", "pid"]),
                      on=["hhid", "pid"], how="left")
    anak = roster.merge(us, on=["hhid", "pid"], how="inner")
    print(f"    individu dengan data pengukuran: {len(anak)}")

    # tanggal pengukuran (jika tidak ada, pakai pertengahan tahun survei)
    ut = aman_baca(g, "us_time", ["ukur_hari", "ukur_bulan", "ukur_tahun"])
    if ut is not None and ut["ukur_bulan"].notna().any():
        kunci = [k for k in ["hhid", "pid"] if k in ut]
        anak = anak.merge(ut.drop_duplicates(kunci), on=kunci, how="left")
        anak["tgl_ukur"] = tanggal(anak["ukur_hari"], anak["ukur_bulan"], anak["ukur_tahun"])
    else:
        anak["tgl_ukur"] = pd.NaT
    n_tanpa = anak["tgl_ukur"].isna().sum()
    anak["tgl_ukur"] = anak["tgl_ukur"].fillna(pd.Timestamp(C.TAHUN[g], 7, 1))
    if n_tanpa:
        print(f"    [i] {n_tanpa} individu tanpa tanggal ukur -> memakai 1 Juli {C.TAHUN[g]}")

    anak["tgl_lahir"] = tanggal(anak["lahir_hari"], anak["lahir_bulan"], anak["lahir_tahun"])
    anak["umur_hari"] = (anak["tgl_ukur"] - anak["tgl_lahir"]).dt.days
    anak["umur_bln"] = np.floor(anak["umur_hari"] / 30.4375)
    # tiga cara menentukan "anak usia 2 tahun" (paper tidak menjelaskan cara yang dipakai)
    syarat = {
        "bulan": anak["umur_bln"].between(C.UMUR_MIN_BLN, C.UMUR_MAX_BLN),          # 24-35 bulan tepat
        "umur_roster": U.bersih_kode(anak["umur_thn"]) == 2,                         # umur (tahun) di roster = 2
        "tahun_lahir": (anak["tgl_ukur"].dt.year - anak["tgl_lahir"].dt.year) == 2,  # tahun survei - tahun lahir = 2
    }
    for nama, m in syarat.items():
        tanda = "  <- dipakai" if nama == C.UMUR_MODE else ""
        print(f"    anak usia 2 tahun ({nama:<11}): {int(m.sum()):5d}{tanda}")
    anak = anak[syarat[C.UMUR_MODE] & anak["umur_hari"].between(0, 1856)].copy()

    # target: HAZ < -2
    anak["jk_who"] = np.where(anak["jk"] == C.JK_LAKI, 1, 2)
    lo, hi = C.BATAS_WAJAR["tinggi_anak"]
    anak["tinggi"] = anak["tinggi"].where(anak["tinggi"].between(lo, hi))
    anak["haz"] = U.hitung_haz(anak["tinggi"].values, anak["umur_hari"].values, anak["jk_who"].values)
    anak["stunting"] = np.where(anak["haz"].isna(), np.nan, (anak["haz"] < C.BATAS_HAZ).astype(float))

    # orang tua
    anak = anak.merge(data_orang_tua(g, roster, "ayah"), on=["hhid", "pid_ayah"], how="left")
    anak = anak.merge(data_orang_tua(g, roster, "ibu"), on=["hhid", "pid_ibu"], how="left")
    print(f"    terhubung ibu: {anak['umur_ibu'].notna().sum()}, ayah: {anak['umur_ayah'].notna().sum()}")

    # riwayat kelahiran & rumah tangga
    anak = data_kelahiran(g, anak)
    kr = aman_baca(g, "kr", [k for k in C.KOLOM if k.startswith("kr_")])
    if kr is not None:
        anak = anak.merge(kr.drop(columns=["pid"], errors="ignore").drop_duplicates("hhid"),
                          on="hhid", how="left")

    anak.insert(0, "gelombang", g)
    anak.insert(1, "tahun_survei", C.TAHUN[g])
    return anak


# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("TAHAP 1 - DATA UNDERSTANDING")
    print("=" * 70)
    print("\n[1] Katalog file .dta")
    ekstrak_zip()
    kat = katalog()
    kand = kandidat(kat)
    cek, tabel_cek = cek_config()
    kode = kode_jawaban()

    with pd.ExcelWriter(C.OUT / "1_katalog_variabel.xlsx") as w:
        tabel_cek.to_excel(w, sheet_name="cek_config")
        kand.to_excel(w, sheet_name="kandidat", index=False)
        kode.to_excel(w, sheet_name="kode_jawaban", index=False)
        for g in C.GELOMBANG:
            sub = kat[kat["gelombang"] == g] if not kat.empty else kat
            sub.to_excel(w, sheet_name=f"IFLS{g}", index=False)
    print(f"  -> {C.OUT / '1_katalog_variabel.xlsx'}")

    belum = cek[cek["hasil"] == "TIDAK ADA"]
    print(f"\n[2] Cek config: {len(belum)} item belum ditemukan (lihat sheet 'cek_config')")
    for g in C.GELOMBANG:
        b = belum[belum["gelombang"] == g]["kunci"].tolist()
        if b:
            print(f"  IFLS{g}: {', '.join(b)}")

    print("\n[3] Pembentukan dataset anak usia 24-35 bulan")
    hasil = [d for g in C.GELOMBANG if (d := bangun_gelombang(g)) is not None]
    if not hasil:
        raise SystemExit("\nTidak ada gelombang yang berhasil dibaca. Cek DATA_DIR di config.py.")
    data = pd.concat(hasil, ignore_index=True)
    data = data[data["stunting"].notna()]
    buang = [c for c in ["lahir_hari", "lahir_bulan", "lahir_tahun", "ukur_hari", "ukur_bulan",
                         "ukur_tahun", "jk_who", "umur_thn"] if c in data]
    data = data.drop(columns=buang)
    data.to_csv(C.OUT / "1_dataset_mentah.csv", index=False)

    print("\nRINGKASAN DATASET MENTAH")
    print(f"  Observasi : {len(data):,} anak (paper: 5.186)")
    print(f"  Variabel  : {data.shape[1]} kolom (paper: 54 variabel)")
    print(data.groupby("gelombang")["stunting"].agg(jumlah="size", stunting="sum").astype(int).to_string())
    print(f"  Prevalensi stunting: {data['stunting'].mean():.2%}")
    print(f"  -> {C.OUT / '1_dataset_mentah.csv'}")

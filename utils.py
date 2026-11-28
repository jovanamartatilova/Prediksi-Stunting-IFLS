"""utils.py - Fungsi bantu: membaca file .dta IFLS, memilih kolom, dan menghitung HAZ (WHO)."""
from functools import lru_cache

import numpy as np
import pandas as pd

import config as C


def cari_file(gel, jenis):
    """Cari file .dta untuk jenis tertentu (roster, us, ch, ...) di folder gelombang `gel`."""
    folder = C.DATA_DIR[gel]
    if not folder.exists():
        return None
    semua = {p.stem.lower(): p for p in folder.rglob("*.dta")}
    kandidat = C.FILE[jenis]
    if isinstance(kandidat, dict):
        kandidat = kandidat.get(gel, [])
    for nama in kandidat:
        if nama.lower() in semua:
            return semua[nama.lower()]
    return None


@lru_cache(maxsize=None)
def daftar_kolom(path):
    """Nama kolom dan label variabel dari file .dta tanpa memuat seluruh data."""
    with pd.read_stata(path, iterator=True) as r:
        label = r.variable_labels()
    return {k.lower(): v for k, v in label.items()}


def pilih_kolom(gel, jenis, kunci):
    """Kembalikan nama kolom pertama dari config.KOLOM[kunci] yang ada di file (atau None)."""
    path = cari_file(gel, jenis)
    if path is None:
        return None
    kandidat = C.KOLOM.get(kunci, [])
    if isinstance(kandidat, dict):
        kandidat = kandidat.get(gel, [])
    if isinstance(kandidat, str):
        kandidat = [kandidat]
    ada = daftar_kolom(str(path))
    for k in kandidat:
        if k and k.lower() in ada:
            return k.lower()
    return None


def baca(gel, jenis, kunci_kolom, kunci_id=True):
    """
    Baca file .dta hanya pada kolom yang dibutuhkan.
    kunci_kolom: list kunci di config.KOLOM. Hasil kolom diberi nama sesuai kuncinya.
    Kunci yang kolomnya tidak ditemukan diisi NaN (dan dicatat di atribut .hilang).
    """
    path = cari_file(gel, jenis)
    if path is None:
        f = C.FILE[jenis]
        f = f.get(gel, []) if isinstance(f, dict) else f
        raise FileNotFoundError(f"IFLS{gel}: file untuk '{jenis}' tidak ditemukan {f}")
    ada = daftar_kolom(str(path))
    id_cols = [c for c in (C.HHID[gel], C.PID[gel]) if kunci_id and c in ada]
    peta = {k: pilih_kolom(gel, jenis, k) for k in kunci_kolom}
    kolom = id_cols + [v for v in peta.values() if v]
    df = pd.read_stata(path, columns=list(dict.fromkeys(kolom)), convert_categoricals=False)
    df.columns = [c.lower() for c in df.columns]
    out = df[id_cols].copy()
    out.columns = ["hhid", "pid"][: len(id_cols)]
    hilang = []
    for k, v in peta.items():
        if v:
            out[k] = pd.to_numeric(df[v], errors="coerce")
        else:
            out[k] = np.nan
            hilang.append(k)
    if "hhid" in out:
        out["hhid"] = out["hhid"].astype(str).str.strip()
    if "pid" in out:
        out["pid"] = pd.to_numeric(out["pid"], errors="coerce")
    out.attrs["hilang"] = hilang
    return out


def bersih_kode(s, kategorik=False):
    """Ubah kode 'tidak tahu / missing' IFLS menjadi NaN (pilihan jawaban: 8/9 juga dianggap kosong)."""
    return s.where(~s.isin(C.KODE_HILANG_KATEGORIK if kategorik else C.KODE_HILANG))


def ya_tidak(s, kode_ya=C.YA):
    """Ubah jawaban ya/tidak IFLS menjadi 1/0 (selain itu NaN)."""
    s = bersih_kode(s, kategorik=True)
    return np.where(s.isna(), np.nan, (s == kode_ya).astype(float))


# ----------------------------------------------------------------------------
# HAZ (z-score tinggi badan menurut umur) dengan metode LMS WHO
# ----------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _tabel_who(jk):
    nama = "boys" if jk == 1 else "girls"
    f = C.WHO_DIR / f"lhfa-{nama}-zscore-expanded-tables.xlsx"
    t = pd.read_excel(f)
    t.columns = [str(c).strip() for c in t.columns]
    return t.set_index("Day")[["L", "M", "S"]]


def hitung_haz(tinggi_cm, umur_hari, jk):
    """HAZ = ((tinggi/M)^L - 1) / (L*S)  sesuai WHO Child Growth Standards."""
    hasil = np.full(len(tinggi_cm), np.nan)
    for i, (h, d, s) in enumerate(zip(tinggi_cm, umur_hari, jk)):
        if pd.isna(h) or pd.isna(d) or s not in (1, 2):
            continue
        t = _tabel_who(int(s))
        d = int(round(d))
        if d not in t.index:
            continue
        L, M, S = t.loc[d]
        hasil[i] = ((h / M) ** L - 1) / (L * S)
    return hasil

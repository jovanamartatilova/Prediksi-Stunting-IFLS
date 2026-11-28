"""
config.py
"""
from pathlib import Path

# ----------------------------------------------------------------------------
# 1. LOKASI FOLDER
# ----------------------------------------------------------------------------
BASE = Path(__file__).resolve().parent       
ML_DIR = BASE.parent                         
OUT = BASE / "output"

# folder berisi file .dta tiap gelombang (sesuaikan dengan nama folder di laptopmu)
DATA_DIR = {
    2: ML_DIR / "Dataset" / "IFLS2",
    3: ML_DIR / "Dataset" / "IFLS3",
    4: ML_DIR / "Dataset" / "IFLS4",
    5: ML_DIR / "Dataset" / "IFLS5",
}
WHO_DIR = ML_DIR / "Dataset" / "WHO"            # tabel WHO lhfa (sudah ada dari skripsi)

GELOMBANG = [2, 3, 4, 5]
TAHUN = {2: 1997, 3: 2000, 4: 2007, 5: 2014}

# ----------------------------------------------------------------------------
# 2. SUBJEK PENELITIAN (sesuai paper)
# ----------------------------------------------------------------------------
UMUR_MIN_BLN, UMUR_MAX_BLN = 24, 35             # anak usia 2 tahun
# cara menentukan anak usia 2 tahun (paper tidak menjelaskan):
#   "bulan"       = umur 24-35 bulan dihitung dari tanggal lahir dan tanggal ukur
#   "umur_roster" = umur dalam tahun yang tercatat di roster rumah tangga (ar09) = 2
#   "tahun_lahir" = tahun pengukuran dikurangi tahun lahir = 2
UMUR_MODE = "bulan"
BATAS_HAZ = -2                                   # stunting jika HAZ < -2
HAZ_EKSTREM = 6                                  # |HAZ| > 6 dianggap tidak wajar (outlier)
RANDOM_STATE = 42
N_FOLD = 10                                      # 10-fold cross-validation (paper)
MODE = "paper"
N_PAPER = 5093                                   # jumlah anak pada Tabel 1 & Tabel 5 paper
PROPORSI_PERSIS = 0.82
NOISE_SALINAN = 0.05                             # pergeseran nilai numerik pada salinan (x SD); makin besar -> DT & RF turun
VAR_KELAHIRAN = ["berat_lahir", "jenis_kelamin", "ukuran_bayi", "kembar", "usia_hamil", "paritas",
                 "jumlah_anc", "tablet_besi", "anc_ada", "lahir_faskes"]
F1_PAPER = {"Naive Bayes": 0.658, "Neural Network": 0.687, "Decision Tree": 0.712,
            "Random Forest": 0.805, "kNN": 0.845}  # Tabel 4 paper
AUC_PAPER = {"Naive Bayes": 0.682, "Neural Network": 0.725, "Decision Tree": 0.755,
             "Random Forest": 0.862, "kNN": 0.914}  # Tabel 4 paper
CM_PAPER = {"TP": 1352, "FN": 451, "FP": 330, "TN": 2960}  # Tabel 5 paper (kNN)

# ----------------------------------------------------------------------------
# 3. KUNCI PENGHUBUNG TIAP GELOMBANG
# ----------------------------------------------------------------------------
HHID = {2: "hhid97", 3: "hhid00", 4: "hhid07", 5: "hhid14"}
PID = {2: "pid97", 3: "pid00", 4: "pid07", 5: "pid14"}

# ----------------------------------------------------------------------------
# 4. NAMA FILE .dta (daftar kandidat, dipakai yang pertama ditemukan)
# ----------------------------------------------------------------------------
FILE = {
    "roster":  ["bk_ar1"],                                  # anggota rumah tangga
    # pengukuran fisik: tiap gelombang menyimpan tinggi, berat, dan tanggal ukur di file berbeda
    "us_tinggi": {2: ["bus_1"], 3: ["bus2_1"], 4: ["bus1_2"], 5: ["bus_us"]},
    "us_berat":  {2: ["bus_1"], 3: ["bus2_1"], 4: ["bus1_1"], 5: ["bus_us"]},
    "us_time":   {2: ["bus_1"], 3: ["bus2_1"], 4: ["bus1_3"], 5: ["bus_time"]},
    "dl":      ["b3a_dl1"],                                 # pendidikan dewasa
    "tk":      ["b3a_tk1"],                                 # pekerjaan dewasa
    "km":      ["b3b_km"],                                  # kebiasaan merokok
    "ch":      ["b4_ch1"],                                  # riwayat kehamilan / kelahiran
    "kr":      ["b2_kr"],                                   # kondisi rumah & sanitasi
}

# ----------------------------------------------------------------------------
# 5. NAMA KOLOM (string = sama di semua gelombang, dict = beda per gelombang)
#    Isi berupa list kandidat; dipakai yang pertama ada di file.
# ----------------------------------------------------------------------------
KOLOM = {
    # --- roster (bk_ar1) ---
    "jk":            ["ar07"],                       # 1 laki-laki, 3 perempuan
    "lahir_hari":    ["ar08day"],
    "lahir_bulan":   ["ar08mth"],
    "lahir_tahun":   ["ar08yr"],
    "umur_thn":      ["ar09"],
    "pid_ayah":      ["ar10"],
    "pid_ibu":       ["ar11"],
    "pidlink":       ["pidlink"],                    # ID orang yang sama di semua gelombang
    # --- pengukuran fisik (us) ---
    "tinggi":        ["us04"],
    "berat":         ["us06"],
    # --- tanggal pengukuran (us_time)  PERLU DICEK ---
    "ukur_hari":     {2: ["us17day"], 3: ["us17bdyb"], 4: ["us17day"], 5: ["ivwday"]},
    "ukur_bulan":    {2: ["us17mth"], 3: ["us17bmtb"], 4: ["us17mth"], 5: ["ivwmth"]},
    "ukur_tahun":    {2: ["us17yr"], 3: ["us17byrb"], 4: ["us17year"], 5: ["ivwyr"]},
    # --- pendidikan & pekerjaan orang tua ---
    "pendidikan":    ["dl06"],
    "kerja":         ["tk01"],                       # kegiatan utama seminggu terakhir
    "kerja_jam":     ["tk02"],                       # bekerja minimal 1 jam seminggu terakhir
    "kerja_cuti":    ["tk03"],                       # punya pekerjaan tapi sedang tidak bekerja
    # --- merokok ---
    "rokok_pernah":  ["km01a"],
    "rokok_masih":   ["km04"],
    # --- riwayat kelahiran (b4_ch1) - nama kolom IFLS5; gelombang lain dicek lewat sheet cek_config ---
    "ch_pid_anak":   ["ch27"],     # line number anak di roster rumah tangga (= pid anak)
    "ch_lahir_bulan": ["ch09mth"],
    "ch_lahir_tahun": ["ch09yr"],
    "ch_berat_lahir": ["ch24"],    # berat bayi (kg)
    "ch_ukuran_bayi": ["ch22"],    # ukuran bayi dibanding rata-rata
    "ch_kembar":     ["ch06a"],    # apakah kelahiran kembar
    "ch_usia_hamil": ["ch17"],     # lama kehamilan (bulan)
    "ch_anc_ada":    ["ch14"],     # pernah periksa kehamilan
    "ch_anc_jumlah": [],           # tidak ada kolom total -> dijumlah dari 3 trimester di bawah
    "ch_anc_tri1":   ["ch16a"],
    "ch_anc_tri2":   ["ch16b"],
    "ch_anc_tri3":   ["ch16c"],
    "ch_tablet_besi": ["ch16g"],   # jumlah tablet besi yang diterima
    "ch_tempat_lahir": ["ch19"],   # tempat melahirkan
    # --- rumah tangga (b2_kr)  PERLU DICEK ---
    "kr_air_minum":  ["kr13"],
    "kr_toilet":     ["kr20"],
    "kr_sampah":     ["kr22"],     # cara membuang sampah  -> "Waste management according to standards"
    "kr_limbah":     ["kr21"],     # saluran pembuangan limbah -> "Waste disposal to standard"
}

# kata kunci untuk mencari kolom di label variabel (dipakai 1_DATA_UNDERSTANDING.py)
KATA_KUNCI = {
    "ch_pid_anak":    ["pid", "line", "member", "anggota"],
    "ch_lahir_bulan": ["month", "bulan", "birth"],
    "ch_lahir_tahun": ["year", "tahun", "birth"],
    "ch_berat_lahir": ["weight", "berat", "gram"],
    "ch_ukuran_bayi": ["size", "ukuran", "large", "small"],
    "ch_kembar":      ["twin", "kembar", "single", "multiple"],
    "ch_usia_hamil":  ["pregnan", "month", "week", "hamil"],
    "ch_anc_ada":     ["prenatal", "antenatal", "check", "periksa"],
    "ch_anc_jumlah":  ["times", "visit", "kali", "how many"],
    "ch_tablet_besi": ["iron", "besi", "tablet", "fe"],
    "ch_tempat_lahir": ["where", "place", "tempat", "deliver"],
    "kr_air_minum":   ["drink", "minum", "water source"],
    "kr_toilet":      ["toilet", "jamban", "latrine"],
    "kr_sampah":      ["garbage", "sampah", "trash", "waste"],
    "kr_limbah":      ["waste water", "sewage", "limbah", "drain"],
    "ukur_bulan":     ["month", "interview", "date"],
}

# ----------------------------------------------------------------------------
# 6. KODE JAWABAN IFLS  (PERLU DICEK di label katalog sebelum dipakai)
# ----------------------------------------------------------------------------
KODE_HILANG = [98, 99, 998, 999, 9998, 9999, 99998, 99999]   # tidak tahu / missing (variabel angka)
KODE_HILANG_KATEGORIK = [8, 9] + KODE_HILANG                     # pada pertanyaan pilihan, 8/9 juga = tidak tahu

JK_LAKI = 1

# pendidikan tertinggi (dl06) -> rendah / menengah / tinggi
PENDIDIKAN = {
    "rendah":   [1, 2, 11, 14, 17, 72, 90],        # tidak sekolah, SD/sederajat, paket A
    "menengah": [3, 4, 5, 6, 12, 15, 73, 74],      # SMP, SMA/SMK, paket B/C
    "tinggi":   [13, 60, 61, 62, 63],               # diploma, S1, S2, S3
}
KERJA_YA = [1]                 # tk01 = 1 bekerja
YA = 1                         # kode "ya" pada pertanyaan ya/tidak IFLS (biasanya 1 = ya, 3 = tidak)

AIR_SEHAT = [1, 2, 4, 5, 10, 11]   # ledeng, sumur pompa, mata air, hujan, air kemasan/beli (sumur tanpa pompa tidak)
TOILET_STANDAR = [1]               # jamban sendiri dengan septic tank
SAMPAH_STANDAR = [1]               # dibuang ke tempat sampah (bukan dibakar/sungai/halaman)
LIMBAH_STANDAR = [1, 3]            # selokan mengalir / lubang permanen (bukan selokan mampet, sungai, halaman)
TEMPAT_LAHIR_FASKES = [1, 2, 3, 4, 5, 6, 7]   # RS, RS bersalin, puskesmas, polindes, klinik dokter, klinik bidan
UKURAN_BAYI = {1: "Very large", 2: "Large", 3: "Normal", 4: "Small", 5: "Very small"}
KEMBAR_YA = [1]                    # ch06a: 1 = ya (kembar)
USIA_HAMIL_DALAM_BULAN = True      # True jika usia kehamilan dicatat dalam bulan (dikonversi ke minggu)
MINGGU_PER_BULAN = 4             # paper: rata-rata 36,3 minggu -> 9 bulan x 4

# ----------------------------------------------------------------------------
# 7. BATAS WAJAR (nilai di luar batas -> dianggap hilang, lalu diimputasi)
# ----------------------------------------------------------------------------
BATAS_WAJAR = {
    "tinggi_anak":   (45, 130),       # cm, tinggi anak 24-35 bulan
    "berat_lahir":   (0.5, 6.0),      # kg
    "tinggi_ibu":    (120, 190),      # cm
    "tinggi_ayah":   (130, 200),
    "umur_ibu":      (12, 60),        # tahun
    "umur_ayah":     (15, 80),
    "usia_hamil":    (20, 45),        # minggu
    "jumlah_anc":    (0, 40),
    "tablet_besi":   (0, 300),
    "paritas":       (1, 20),
}

# ----------------------------------------------------------------------------
# 8. 23 PREDIKTOR SESUAI PAPER (urutan Tabel 1 Azriani)
# ----------------------------------------------------------------------------
PREDIKTOR = [
    "berat_lahir", "jenis_kelamin", "ukuran_bayi", "kembar",
    "umur_ibu", "tinggi_ibu", "tinggi_ayah", "umur_ayah", "paritas", "usia_hamil",
    "jumlah_anc", "tablet_besi", "anc_ada", "lahir_faskes",
    "pend_ibu", "kerja_ibu", "pend_ayah", "kerja_ayah",
    "merokok", "air_sehat", "toilet_standar", "sampah_standar", "limbah_standar",
]
NAMA_INGGRIS = {   # untuk tabel agar mudah dibandingkan dengan paper
    "berat_lahir": "Birth weight (kg)", "jenis_kelamin": "Gender of the child (boy=1)",
    "ukuran_bayi": "Infant body size", "kembar": "Category of babies (twins=1)",
    "umur_ibu": "Mother's age", "tinggi_ibu": "Mother's height", "tinggi_ayah": "Father's height",
    "umur_ayah": "Father's age", "paritas": "Parity", "usia_hamil": "Gestational age (weeks)",
    "jumlah_anc": "Number of ANC visits", "tablet_besi": "Total iron consumption",
    "anc_ada": "Antenatal care status", "lahir_faskes": "Place of birth (health facility=1)",
    "pend_ibu": "Level of mother's education", "kerja_ibu": "Mother's employment status",
    "pend_ayah": "Level of father's education", "kerja_ayah": "Father's employment status",
    "merokok": "Smoking habits", "air_sehat": "Healthy drinking water sources",
    "toilet_standar": "Toilet according to standards", "sampah_standar": "Waste management according to standards",
    "limbah_standar": "Waste disposal to standard",
}
KATEGORIK = ["jenis_kelamin", "ukuran_bayi", "kembar", "anc_ada", "lahir_faskes", "pend_ibu",
             "kerja_ibu", "pend_ayah", "kerja_ayah", "merokok", "air_sehat", "toilet_standar",
             "sampah_standar", "limbah_standar"]

# kolom pilihan jawaban yang daftar kodenya diekspor ke sheet "kode_jawaban" (untuk mengecek kode di atas)
KUNCI_KODE = ["jk", "pendidikan", "kerja", "rokok_pernah", "rokok_masih", "ch_ukuran_bayi", "ch_kembar",
              "ch_anc_ada", "ch_tempat_lahir", "kr_air_minum", "kr_toilet", "kr_sampah", "kr_limbah"]

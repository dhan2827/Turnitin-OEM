# Academic V4 — benchmark dataset publik

Dari `D:\PROJEK\AntiKopas\dataset\academic_v4` pada Windows PowerShell 5.1.
Gunakan `work\training-venv` yang sudah terpasang. Importer membaca lima
file yang sudah tersedia di `work\public-datasets`. Tidak ada pengunduhan.
Jalur jurnal tetap tersedia lewat `AcademicV4.ps1` dan `AcademicV4-MVP.ps1`.

```powershell
Set-Location D:\PROJEK\AntiKopas\dataset\academic_v4
.\AcademicV4-Public.ps1 -Stage Inspect
.\AcademicV4-Public.ps1 -Stage Prepare -Target 4000 -DryRun
.\AcademicV4-Public.ps1 -Stage Prepare -Target 4000
```

`Inspect` dan `-DryRun` tidak menulis file. Prepare menyimpan statistik
dan hash sumber ke `work\public-minilm\public-prepared.json`. Split
direkonstruksi deterministik dari berkas lokal. Target training dapat
diatur ke 3000–5000. Jumlah lebih rendah dilaporkan. Kolom asli,
kelas setelah seleksi kualitas, kontradiksi NLI yang memenuhi aturan,
dan pengurangan karena kebocoran bisa dilihat melalui manifest.

Parafrase memakai label asli. IndoNLI hanya dapat menambah negatif train
untuk kontradiksi dengan satu negasi eksplisit pada klaim yang secara
leksikal sama. Ini heuristik. Tidak ada pemetaan entailment atau neutral.
Maksimal 20% dari training berasal dari IndoNLI. Seluruh grup sumber
dibentuk dari teks yang dinormalisasi dan `premise_id` sebelum memilih
split. Duplikat terbalik dan konflik label ditangani. Holdout mengambil
hanya baris test parafrase asli yang lolos seleksi. Komponen yang
menyentuh test tidak dipakai untuk train/dev/calibration. Dev serta
calibration berasal dari para train. Validator memerlukan dua kelas
di setiap split. Jika data aktual menghasilkan split kosong atau terlalu
kecil, hentikan dan periksa statistik. Jangan memindahkan baris test
ke train untuk memenuhi target.

## Verifikasi hak dan segel

```powershell
Copy-Item .\templates\public-approval.json .\work\public-minilm\public-approval.json
# Isi keputusan reviewer dan bukti hak setelah pemeriksaan tiap dataset.
.\AcademicV4-Public.ps1 -Stage Validate -DryRun
.\AcademicV4-Public.ps1 -Stage Validate
```

Hak dataset belum diasumsikan. Untuk IndoNLI, cocokkan checkout atau rilis
dengan sumber resmi dan baca ketentuan penggunaan materi asal. Untuk
`id-paraphrase-detection`, identifikasi repositori/rilis yang benar dan
telusuri hak atas pasangan asli, terjemahan, atau data turunan. Visibilitas
publik dan lisensi kode saja tidak cukup untuk menyimpulkan hak dataset.
Isi URL bukti, lisensi, revisi, dan map nama input ke hash SHA256 per
dataset dari `public-prepared.json`. Tandai pemeriksaan hak hanya jika
izin penggunaan untuk eksperimen ini jelas. Validate juga mengunci hash
persetujuan. Prepare/Validate dapat dijalankan lagi dengan masukan sama
untuk resume. Gunakan nama `-Run` baru jika data, izin, atau target berubah.

## Training dan evaluasi

Verifikasi izin dan provenance bobot lokal
`..\..\models\antikopas-cross-encoder`. Siapkan
`work\public-minilm\base-approval.json` dari template. Perintah berikut
hanya menghitung hash artefak dan menjalankan pengecekan prasyarat:

```powershell
& .\work\training-venv\Scripts\python.exe .\experiment_model.py --inspect-base ..\..\models\antikopas-cross-encoder
.\AcademicV4-Public.ps1 -Stage Train -DryRun
```

Setelah dataset dan bobot dasar disetujui, jalankan training di laptop:

```powershell
.\AcademicV4-Public.ps1 -Stage Train -RunTraining
# Untuk checkpoint Trainer yang utuh dari run terputus:
# .\AcademicV4-Public.ps1 -Stage Train -RunTraining -Resume
.\AcademicV4-Public.ps1 -Stage Evaluate -DryRun
.\AcademicV4-Public.ps1 -Stage Evaluate
```

Recipe publik memakai MiniLM, raw logit, FP16, panjang 128, microbatch 1,
akumulasi 8, LR 2e-5, maksimal tiga epoch, seed 42, dan early stopping.
Evaluasi mengalibrasi threshold V1 dan V4 secara terpisah pada split
calibration yang sama, lalu memakai holdout yang sama untuk keduanya.
Gunakan `-Device cuda` jika ingin laporan perangkat kedua, tanpa memilih
ulang model berdasarkan holdout. Hard-negative FPR pada holdout merupakan
proxy untuk negatif parafrase dengan overlap token tinggi. Paraphrase
recall berasal dari pasangan positif berlabel asli. V1 menggunakan panjang
referensi 512, V4 memakai 128 sesuai recipe. Hasil ini benchmark pasangan
publik dan tidak dapat meloloskan kandidat untuk deployment atau
membuktikan akurasi deteksi plagiarisme akademik.

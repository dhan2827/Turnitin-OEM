# Diagnostik checkpoint cross-encoder

Dari folder backend `AntiKopas`, dengan environment Python backend aktif:

```powershell
python .\tools\benchmark_cross_encoder.py --checkpoint .\models\antikopas-cross-encoder |
    Out-File -Encoding utf8 "$env:TEMP\antikopas-checkpoint-benchmark.json"
```

Ulangi `--checkpoint` untuk membandingkan bobot lokal. Gunakan
`--calibration-only` untuk melewati test historis. Opsi `--calibration` dan
`--evaluation` menerima CSV `text_a,text_b,label` dengan kolom kategori
opsional. Label 0 berarti negatif dan 1 berarti positif.

Skrip menggunakan CPU dan hanya memuat checkpoint lokal. JSON berisi hash
bobot, konfigurasi, tokenizer, dan CSV, serta versi dependency, distribusi
logit, ROC-AUC, average precision, dan confusion matrix agregat serta per
kategori. JSON tidak menyalin isi pasangan. Threshold dipilih dari kalibrasi,
kemudian diterapkan pada set evaluasi. Pasangan identik atau terbalik lintas
split ditolak. Independensi sumber dan keluarga klaim harus diperiksa
terpisah.

## Hasil rujukan dari baseline 3822df1

Checkpoint aktif `models/antikopas-cross-encoder` memiliki SHA256
`5f82d71514e570cb1e38c203a7e175e1948b9da9bbecedde0ae1f407a0baae09`.
Commit `6b2191b` memasangkan threshold 2.1285 dengan path Academic V2.
Commit `ce59bf6` beralih ke path V1 sambil mempertahankan angka tersebut.
Bobot Academic V2 dan V3 tidak tersedia pada checkout ini.

Pada 384 pasangan kalibrasi sintetis historis, ROC-AUC adalah 0,579 dan
average precision 0,611. Threshold F1 tertinggi masih memberi FPR 91,15%.
Kandidat dengan precision minimal 85% mencapai recall 10,94%. Pada 384
pasangan test historis, ROC-AUC adalah 0,583 dan average precision 0,592.
Threshold production menghasilkan TP 192, TN 1, FP 191, FN 0.
Hasil 256 dan 512 token identik karena pasangan historis terpanjang hanya
189 token. Uji ini mengukur klasifikasi pasangan tanpa retrieval atau BGE-M3.
Angka tersebut merupakan diagnostik historis. Gunakan holdout independen
untuk menilai calon model pengganti.

Gunakan skor raw logit pada threshold raw. Aktivasi default checkpoint aktif
dan `Identity` menghasilkan skor sama pada probe. Sigmoid mengubah skala
skor, dan softmax satu logit menghasilkan 1 untuk setiap pasangan.

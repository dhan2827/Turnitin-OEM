# Academic V4 MVP — Windows

Mulai dari `D:\PROJEK\AntiKopas\dataset\academic_v4`. Gunakan environment
training yang sudah ada. Jalur riset tetap tersedia lewat `AcademicV4.ps1`.

## 1. Review dan ambil sumber

```powershell
Set-Location D:\PROJEK\AntiKopas\dataset\academic_v4
.\AcademicV4-MVP.ps1 -Stage ReviewSources -DryRun
.\AcademicV4-MVP.ps1 -Stage ReviewSources -Budget 30
```

Pencarian memakai CSV yang sudah ada. Kandidat berpetunjuk CC BY 4.0/CC0
diprioritaskan sambil menginterleaving topik. Hasil dan kegagalan per halaman
ada di `work\pilot\review-hints-*.csv`. Cache HTML-metadata berlaku 24 jam,
dan cooldown `Retry-After` dipertahankan. Alat mengambil hanya HTML publik,
dengan jeda dan batas request. Untuk DOI, kolom `page_publisher_hint` dapat
menunjukkan tujuan redirect yang belum dikunjungi. Periksa URL penerbit,
salin URL artikel langsung ke `article_url`, lalu jalankan kembali tahap
review dengan path `-Review` dari file yang diedit dan budget seperlunya.
Isi bukti versi serta hak di tingkat artikel sesuai
[panduan review](WINDOWS_V4_WORKFLOW.md). Tautan CC pada footer situs dan
PDF hint tetap petunjuk. `download_url`, persetujuan, dan status
`verified` adalah keputusan manusia.

Setelah inspeksi, simpan review terpilih sebagai `work\pilot\review.csv`.
Simpan salinan review lama jika sudah ada keputusan yang perlu dipertahankan.

```powershell
.\AcademicV4-MVP.ps1 -Stage Download -DryRun
.\AcademicV4-MVP.ps1 -Stage Download
.\AcademicV4-MVP.ps1 -Stage Extract
.\AcademicV4-MVP.ps1 -Stage Plan
```

Target awal 30–60 sumber jika layak. Gunakan `-Resume` untuk unduhan dan
ekstraksi. Jika unduhan resume menghasilkan `sources-*.csv`, pilih
manifest lengkap dan tempatkan di `work\pilot\sources.csv` sebelum
Plan/Generate. Tinjau `extracted\quality.csv` dan keluarkan sumber
bermasalah. Jangan memasukkan berkas atau CSV kerja ke Git.

## 2. Siapkan pasangan dengan pembagian sumber lebih dulu

Isi `work\pilot\source-plan.csv`. Topik disalin dari review sebagai
usulan. Kelompokkan versi karya dan keluarga klaim, lalu bagi sumber antara
`train`, `dev`, `calibration`, `holdout`. Sisakan beberapa karya per
split dan gunakan beberapa topik untuk train serta evaluasi. Misalnya 65%
karya untuk train, 10% dev, 12,5% kalibrasi, 12,5% holdout sebagai titik
awal. Validator menolak konflik kelompok dan cuplikan lintas split.

```powershell
.\AcademicV4-MVP.ps1 -Stage Generate
```

Generator membuat exact copy, near copy, negatif lemah berbeda klaim
dalam topik yang sama, dan negatif lintas topik. Pasangan diambil dari
berbagai sumber dengan batas kategori. Target 800 training dan 150
evaluasi, bergantung kelayakan sumber. Jumlah kecil dilaporkan dan
dataset yang hanya punya satu kelas tidak lolos. Kurator perlu meninjau
sampel label lemah. Berbeda keluarga klaim belum tentu berbeda makna.
Dev juga memakai label lemah.

Untuk menambah variasi semantik, ekspor batch **sebelum** Generate biasa:

```powershell
.\AcademicV4-MVP.ps1 -Stage Generate -BatchOut .\work\pilot\ai-anchors.json
# Setelah reviewer memeriksa usulan, jalankan Generate sebagai gantinya:
.\AcademicV4-MVP.ps1 -Stage Generate -BatchIn .\work\pilot\ai-proposals.json
```

Batch berisi maksimal 60 anchor train. Jika menggunakan ChatGPT/Codex
secara manual, gunakan hanya cuplikan yang boleh dibagikan. Minta usulan
beragam yang mempertahankan klaim parafrase atau mengubah **satu** unsur
bermakna untuk negatif. Format JSON berupa array objek dengan
`anchor_id`, `text_b`, `category`, `tool_revision`, dan `notes`.
Kategori tambahan yang diterima: `paraphrase_high_overlap`,
`paraphrase_low_overlap`, `contradiction_negation`,
`different_number_result`, `different_population_object`,
`different_effect_direction`, `generic_academic`. Jangan kirim sumber
kalibrasi/holdout. Alat tidak memanggil API AI. Usulan dicatat sebagai
sintetis, dan kurator memeriksa makna, angka, populasi, serta repetisi.

## 3. Label evaluasi dan segel

`work\pilot\eval-labels.csv` hanya berisi pasangan cuplikan asli dari
sumber kalibrasi/holdout, dengan kolom label dan kategori kosong.
Reviewer mengisi label berdasarkan [pedoman](ANNOTATION_ID.md), termasuk
kesamaan substansial, sitasi per sisi, dan kelayakan bukti. Isi `category`
menggunakan kode di `schema.json`. Baris ambigu dikeluarkan dari metrik.
Bila evaluasi tidak punya cukup contoh positif, pilih sumber reservasi
dengan pembahasan atau kutipan yang berhubungan dan ulangi pada run baru
sebelum mengunci evaluasi. Jangan memakai pola generator train untuk
menciptakan data evaluasi.

Salin `templates\mvp-approval.json` ke `work\pilot\mvp-approval.json`.
Isi setelah review kelompok, sampel label lemah, dan evaluasi manusia
selesai. Setujui training secara eksplisit hanya jika siap.

```powershell
.\AcademicV4-MVP.ps1 -Stage Validate
```

## 4. MiniLM di Windows

Verifikasi provenance dan hak bobot lokal sebelum mengisi
`templates\base-approval.json`. Jika bobot V1 tidak memiliki bukti izin
yang memadai, gunakan MiniLM dasar lain dengan izin yang terverifikasi.
Perintah `experiment_model.py --inspect-base PATH` membantu mengisi hash,
bukan membuktikan izin. Lihat [panduan manifest](WINDOWS_V4_WORKFLOW.md).

```powershell
$base = '.\work\base-minilm'
$approval = '.\work\minilm-approval.json'
.\AcademicV4-MVP.ps1 -Stage Train -Base $base -BaseApproval $approval -DryRun
# Setelah izin: ganti -DryRun dengan -RunTraining. Tambahkan -Resume jika sesuai.
.\AcademicV4-MVP.ps1 -Stage Evaluate -DryRun
# Setelah checkpoint tersedia: jalankan Evaluate tanpa -DryRun.
```

Trainer tetap memakai raw logit, FP16, microbatch 1, akumulasi 8, panjang
128, early stopping, dan resume. Evaluasi membandingkan V1 dan MiniLM pada
pasangan yang sama. Threshold masing-masing dikunci dari kalibrasi.
Laporan juga memuat V1 dengan threshold production sebagai referensi.
Panjang input training MiniLM dan referensi V1 dicatat. Tinjau penurunan
FPR hard negative beserta recall parafrase dan exact/near copy. Jika
hasil belum membaik, pertahankan V1. Hasil MVP bersifat diagnostik.
Kontrak MVP tidak memenuhi syarat pemeriksaan deployment jalur riset.

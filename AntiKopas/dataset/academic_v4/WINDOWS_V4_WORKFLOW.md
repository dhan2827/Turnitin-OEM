# Alur Academic V4 di Windows

Gunakan PowerShell 5.1 dan environment `work\training-venv` yang sudah
lulus smoke test RTX 2050 berdasarkan pengujian Windows pengguna. Tidak ada
langkah instalasi ulang. Jalankan dari `D:\PROJEK\AntiKopas\dataset\academic_v4`.
Simpan hasil kerja di `work\`. Direktori itu diabaikan Git.

## 1. Review CSV yang sudah dikumpulkan

```powershell
Set-Location D:\PROJEK\AntiKopas\dataset\academic_v4
$pending = '.\work\pending-20261128-124552-527.csv'
.\AcademicV4.ps1 -Stage Status -Pending $pending
.\AcademicV4.ps1 -Stage VerifySources -Pending $pending -DryRun
.\AcademicV4.ps1 -Stage VerifySources -Pending $pending
```

Dry-run membaca CSV aktual, menghitung petunjuk lisensi dan topik, dan tidak
menghubungi API. Buka `work\pilot\review.csv` dengan kolom diimpor sebagai
teks. `needs_manual_review` berarti ada petunjuk untuk diperiksa.
`pending` berarti pemeriksaan belum dilakukan. Isi `rejected` dan alasan
untuk sumber yang tidak memenuhi syarat.

Hanya tandai `verified` setelah reviewer membuka bukti pada **artikel dan
versi file yang akan digunakan**. Lengkapi identitas karya, bahasa isi,
lisensi CC BY 4.0 atau CC0, URL dan kutipan bukti, tanggal, versi, dan ID
reviewer. Isi `rights_confirmed=yes` dan catat cakupan penggunaan, syarat
atribusi, serta hasil pemeriksaan materi pihak ketiga dalam `review_notes`.
Simpan karya lain atau versi berbeda dengan ID sesuai aturan pilot.
`download_url` boleh diisi dengan URL HTTPS publik langsung untuk PDF
versi yang disetujui, tanpa token akses. Untuk akses manual, biarkan kolom
itu kosong, letakkan PDF atau TXT di `work\pilot\artifacts\<source_id>.<ext>`,
dan isi hash SHA256 file tersebut pada `content_sha256`, misalnya
`(Get-FileHash .\work\pilot\artifacts\S001.pdf -Algorithm SHA256).Hash.ToLowerInvariant()`. Berhenti untuk
review jika bukti, bahasa, versi, atau cakupan hak masih meragukan.

Audit parser kolektor terpisah mengonfirmasi bahwa OpenAlex melaporkan
bahasa metadata dan lisensi per lokasi. DOAJ memasok metadata bibliografi
dan identifier, dengan lisensi artikel/jurnal jika tersedia. Crossref
mendepositkan URL lisensi untuk versi tertentu dan dapat mencatat awal
berlakunya. Field yang kosong, lisensi generik, atau lisensi lokasi lain
tetap petunjuk. Penilaian berlaku pada artikel dan artefak yang dipilih.

- [OpenAlex Work object](https://docs.openalex.org/api-entities/works/work-object)
- [DOAJ Article Search schema](https://github.com/DOAJ/doaj/blob/develop/portality/api/current/discovery_api_article_swag.json)
- [Crossref REST API dan versi lisensi](https://github.com/CrossRef/rest-api-doc)

## 2. Akuisisi dan ekstraksi

```powershell
.\AcademicV4.ps1 -Stage VerifySources -Pending $pending -Resume -DryRun
.\AcademicV4.ps1 -Stage DownloadVerified -Pending $pending -DryRun
.\AcademicV4.ps1 -Stage DownloadVerified -Pending $pending
.\AcademicV4.ps1 -Stage Extract
```

Unduhan hanya untuk versi yang direview manusia, maksimal lima request per
run, dengan jeda dan cooldown `Retry-After`. Redirect ditolak. Jika
penerbit memerlukan interaksi atau permintaan berulang, gunakan akses
publik manual yang diizinkan lalu catat hash file. `-Resume` memakai
artefak yang hash dan identitas review-nya masih cocok. Jika manifest lama
sudah ada, tahap unduh menulis manifest versi baru. Gunakan path yang
dicetak sebagai `-Sources` pada tahapan selanjutnya. Periksa
`download-errors-*.csv` dan `extracted\quality.csv`. Penanda bahasa hanya
heuristik. Tinjau teks pendek, bahasa, OCR yang hilang, dan duplikasi
sebelum memakai cuplikan. Ekstraksi `-Resume` memakai hash berkas dan teks
yang cocok. Artefak, cache, dan laporan disimpan lokal.

## 3. Kurasi dan anotasi

```powershell
Copy-Item .\templates\proposals.csv .\work\pilot\proposals.csv
# Isi proposal kurator dari sumber dan teks yang telah direview.
.\AcademicV4.ps1 -Stage PreparePairs
.\AcademicV4.ps1 -Stage ValidateDataset
.\AcademicV4.ps1 -Stage PrepareAnnotation
# Distribusikan hanya annotator_a.csv dan annotator_b.csv kepada penilai masing-masing.
.\AcademicV4.ps1 -Stage Agreement
# Setelah adjudikator mengisi keputusan di adjudication.csv:
.\AcademicV4.ps1 -Stage Finalize
.\AcademicV4.ps1 -Stage Groups
# Isi split per grup di splits.csv, lalu validasi ulang.
.\AcademicV4.ps1 -Stage ValidateDataset
```

Gunakan `-Draft` untuk batch pilot parsial sebelum mengunci 180 slot.
Terapkan [pedoman anotasi](ANNOTATION_ID.md). Kurasi lintas topik, sumber,
dan keluarga klaim. Transformasi dan bantuan AI yang dipakai kurator
memerlukan anchor, locator, dan catatan metode/revisi. Label tetap keputusan
manusia. `Agreement` melaporkan Cohen's kappa per dimensi. `Finalize`
mengarantina keputusan yang masih ambigu. `PrepareAnnotation -Resume`
memeriksa lembar buta dan mempertahankan lembar yang sudah diisi. Tahap
dengan keluaran tidak berubah dapat diteruskan dari file terdahulu. Untuk
mengulang kurasi/finalisasi dengan masukan baru, gunakan nama run atau
folder keluaran baru agar anotasi lama tetap utuh. Kegagalan tahap otomatis
dicatat di `stage-errors.jsonl` tanpa nilai kunci atau teks.

## 4. Kunci dataset sebelum persiapan training

Dalam direktori release terpisah di `work`, tempatkan
`sources.csv`, `pairs.csv`, `final_labels.csv`, `splits.csv`, dan
`approval.json` yang disalin dari `templates\release-approval.json`.
Reviewer mengisi attestation setelah memeriksa anotasi, lisensi, kappa,
adjudikasi, dan group split. Validasi membuat `release.json` berisi hash.
Pilot 180 tidak membuka training. Setelah kualitas anotasi disetujui,
setel `pilot_annotation_approved` di approval pilot **sebelum** menyegelnya.
Siapkan proposal dan output baru untuk perluasan, lalu gunakan
`PreparePairs -ApprovedPilot <folder-pilot-tersegel>`. Untuk group split
dan lembar buta perluasan, gunakan `-Draft` pada tahap pilot, lalu segel
dengan `phase=expanded` pada approval release baru. Gunakan holdout
independen hasil kurasi yang belum dipakai untuk pengembangan, dan
pastikan kedua kelas tersedia pada setiap split. Validator memeriksa
kebocoran kelompok, duplikasi, dan cuplikan holdout terhadap set lama
yang diketahui. Reviewer tetap memeriksa near-duplicate semantik.

```powershell
$release = '.\work\expanded-release'
.\AcademicV4.ps1 -Stage ValidateDataset -Release $release -DryRun
.\AcademicV4.ps1 -Stage ValidateDataset -Release $release
```

## 5. Eksperimen kemudian, dengan izin menjalankan training

Periksa lisensi, revisi, dan izin bobot **sebelum** menyediakan checkpoint
dasar lokal. Salin `templates\base-approval.json`, lalu isi bukti dan
`file_sha256`. Listing hash tidak menjalankan model:

```powershell
$python = '.\work\training-venv\Scripts\python.exe'
& $python .\experiment_model.py --inspect-base .\work\base-minilm
.\AcademicV4.ps1 -Stage Train -Run model1 -Release $release -Model minilm -Base .\work\base-minilm -BaseApproval .\work\minilm-approval.json -DryRun
.\AcademicV4.ps1 -Stage Train -Run model1 -Release $release -Model indobert-lora -Base .\work\base-indobert -BaseApproval .\work\indobert-approval.json -DryRun
```

Berhenti pada dry-run hingga ada persetujuan menjalankan eksperimen.
`-RunTraining` harus diberikan eksplisit untuk memulai. Default RTX 2050
adalah panjang 128, microbatch 1, accumulation 8, FP16, seed 42, dan
gradient checkpointing. LoRA memakai rank 8 pada query/value. Early
stopping memakai dev loss. `-Resume` membutuhkan konfigurasi dan hash
yang sama serta checkpoint Trainer utuh. Jika OOM, coba run baru dengan
panjang 128 dan microbatch 1. Jika konfigurasi minimum penuh masih OOM,
pertimbangkan slot GPU gratis Colab/Kaggle. Clone fork, sediakan release
dan bobot lokal yang haknya sudah diperiksa dan boleh dipindahkan, cocokkan
dependensi, aktifkan GPU, lalu panggil CLI Python yang dipetakan wrapper.
Jangan transfer PDF mentah atau data privat. Pilihan notebook bergantung
kuota layanan. Simpan checkpoint secara lokal atau ke storage privat yang
diizinkan. Tidak ada training atau unduhan model otomatis.

Setelah kandidat tersedia, evaluasinya dapat dijalankan terpisah pada CPU
dan GPU dengan file laporan berbeda:

```powershell
.\AcademicV4.ps1 -Stage Evaluate -Run model1 -Release $release -WithV1 -Candidate '.\work\model1\train-minilm\model','.\work\model1\train-indobert-lora\model' -IndoBertBase .\work\base-indobert -Device cpu -DryRun
```

Hilangkan `-DryRun` hanya untuk evaluasi yang sudah dijadwalkan. Gunakan
`-Device cuda` untuk pengukuran perangkat kedua. Threshold dipilih pada
kalibrasi sebelum holdout dinilai. Laporan mencatat confusion matrix,
FPR/FNR, AP, ROC-AUC, metrik per kategori, CI bootstrap kelompok bila
cukup, latensi satu pasangan, RSS tersampel, dan VRAM puncak. Bandingkan
panjang input pada laporan karena V1 mempertahankan referensi 512,
sedangkan kandidat memakai panjang training masing-masing. Tetapkan
kandidat utama sebelum membuka holdout dan gunakan holdout baru jika
hasilnya dipakai untuk memperbaiki model lagi.

Pemeriksaan akhir kandidat, sesudah laporan evaluasi dihasilkan:

```powershell
.\AcademicV4.ps1 -Stage CheckCandidate -Release $release -Candidate .\work\model1\train-minilm\model -Report '<path-laporan-evaluasi>'
```

`CheckCandidate` membandingkan manifest dengan hash bobot, tokenizer,
release, kontrak raw logit, dependensi, dan hasil evaluasi. Kandidat gagal
jika target belum tercapai, kalibrasi tidak menemukan ambang yang memenuhi
target, atau dukungan holdout terlalu kecil. Ini pemeriksaan offline.
Tidak ada hook yang memuat kandidat ke production.

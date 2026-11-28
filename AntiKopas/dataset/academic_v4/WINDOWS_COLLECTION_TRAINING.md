# Academic V4 di Windows

Jalankan langkah berikut dari folder backend `AntiKopas` di Windows
PowerShell 5.1. Folder kerja hanya untuk dataset pilot. [Pedoman
anotasi](ANNOTATION_ID.md) tetap menjadi sumber aturan label.

## 1. Temukan metadata

```powershell
Set-Location .\dataset\academic_v4
powershell.exe -NoProfile -File .\Collect-AcademicSources.ps1 -DryRun
```

Untuk OpenAlex, sediakan API key dari akun gratis melalui variabel proses
`OPENALEX_API_KEY`. Gunakan cara penyimpanan lokal yang sudah biasa dipakai
untuk kredensial. `CROSSREF_MAILTO` opsional untuk polite pool. Kolektor
tidak membaca `.env`. Saat key OpenAlex absen, job tersebut dicatat sebagai
gagal dan DOAJ serta Crossref tetap diproses. Kolektor tidak membeli kuota.

```powershell
powershell.exe -NoProfile -File .\Collect-AcademicSources.ps1
# Ulangi dari cache setelah berhenti, atau untuk mencoba job yang gagal.
powershell.exe -NoProfile -File .\Collect-AcademicSources.ps1 -Resume
```

Defaultnya enam topik, maksimum 18 request per run, jeda biasa 2 detik, dan satu halaman per
kombinasi provider dan topik, dan maksimal 10 hasil per halaman. Jalankan
satu kolektor pada satu waktu. Impor CSV sebagai teks sesuai petunjuk pilot. Cache sukses berlaku 24 jam. Opsi resume
memakai kembali sukses tersimpan pada pencarian yang sama. Pada 429/503,
penyedia dijeda sesuai `Retry-After` dengan minimum 60 detik dan tanpa
retry otomatis. Redirect ditolak. File `work/pending-*.csv` memuat kandidat
yang sudah dideduplikasi. `work/failures-*.csv` memuat kegagalan tanpa URL
request atau kredensial. Lisensi, versi, dan bahasa yang belum dikonfirmasi
tetap petunjuk. `metadata_sha256` adalah hash rekaman metadata.

## 2. Siapkan environment training terpisah

```powershell
powershell.exe -NoProfile -File .\Setup-Training.ps1 -PlanOnly
powershell.exe -NoProfile -File .\Setup-Training.ps1
powershell.exe -NoProfile -File .\Test-GPU.ps1
```

Setup memakai Windows x64 Python 3.12 dan membuat
`work/training-venv`. PyTorch `2.8.0+cu126` memiliki wheel resmi CPython
3.12 Windows x64. NVIDIA memasangkan CUDA 12.6 Update 3 dengan driver
Windows 561.17. Driver yang dilaporkan, 566.07, lebih baru. Wheel
PyTorch menyediakan runtime CUDA. Setup tidak membutuhkan CUDA Toolkit
untuk smoke test dan tidak memasang driver. Wheel GPU dan dependensinya
dapat memakai ruang disk beberapa GB. Dependensi utama dipin. Simpan
`pip freeze` di folder kerja bila perlu mereproduksi resolusi transitif.

- [Indeks wheel PyTorch cu126](https://download.pytorch.org/whl/cu126/torch/)
- [Rilis PyTorch 2.8](https://github.com/pytorch/pytorch/releases/tag/v2.8.0)
- [Catatan rilis NVIDIA CUDA 12.6.3](https://docs.nvidia.com/cuda/archive/12.6.3/cuda-toolkit-release-notes/index.html)
- [Paket Windows resmi NVIDIA CUDA 12.6.3 dan driver 561.17](https://developer.download.nvidia.com/compute/cuda/12.6.3/local_installers/cuda_12.6.3_561.17_windows.exe)

Untuk RTX 2050 4 GB, mulai eksperimen mendatang dengan MiniLM dan batch
kecil. Untuk LoRA IndoBERT, coba panjang 128–256 token, microbatch 1,
gradient accumulation, dan adapter kecil, misalnya rank 4–8. Ukur VRAM
puncak sebelum menaikkan batch atau panjang input. VRAM aktual bergantung
pada beban desktop, dtype, dan optimizer. Smoke test hanya menjalankan
forward pass kecil dan tensor CUDA. Workspace ini belum menguji RTX 2050.

## 3. Verifikasi, ekstrak, dan buat proposal

```powershell
New-Item -ItemType Directory -Path .\work\artifacts -Force
Copy-Item .\templates\sources.csv .\work\sources.csv
Copy-Item .\templates\proposals.csv .\work\proposals.csv
$trainPython = '.\work\training-venv\Scripts\python.exe'
```

Buka halaman artikel penerbit dan periksa bahasa isi, versi, lisensi
CC BY 4.0 atau CC0 yang berlaku pada artikel, dan pengecualian materi pihak
ketiga. Catat URL bukti dan kutipan pernyataan lisensi di `sources.csv`.
Setelah pemeriksaan hak, simpan file yang dipilih sebagai
`work/artifacts/<source_id>.pdf` atau `<source_id>.txt`. Isi hash SHA256
lowercase pada manifest, misalnya:

```powershell
(Get-FileHash .\work\artifacts\S001.pdf -Algorithm SHA256).Hash.ToLowerInvariant()
& $trainPython .\prepare_pairs.py extract --sources .\work\sources.csv --artifacts .\work\artifacts --out .\work\extracted
```

Kurator mengisi `proposals.csv` dengan sumber dari ekstraksi dan ID
keluarga klaim, memakai beberapa topik, karya, dan keluarga. Metode per sisi
adalah `verbatim`, `human_transform`, atau `ai_assisted`. Transformasi
membutuhkan anchor persis dari ekstraksi, locator, dan catatan metode.
Untuk bantuan AI, catat alat/revisi serta apa yang diubah dan periksa
hasilnya secara manual. Alat ini sendiri tidak memanggil AI. Output
provenance kurator disimpan terpisah dari lembar anotator.

```powershell
& $trainPython .\prepare_pairs.py prepare --sources .\work\sources.csv --proposals .\work\proposals.csv --extracted .\work\extracted --out .\work\pairs.csv --provenance .\work\proposal-provenance.csv
$inputs = @('--sources', '.\work\sources.csv', '--pairs', '.\work\pairs.csv')
& $trainPython .\pilot.py validate @inputs
& $trainPython .\pilot.py blind @inputs --out .\work\blind.csv
Copy-Item .\work\blind.csv .\work\annotator_a.csv
Copy-Item .\work\blind.csv .\work\annotator_b.csv
```

Untuk batch parsial gunakan `--draft` pada validasi dan pembuatan lembar
buta. Hilangkan flag itu untuk memeriksa kuota 180 pasangan. Bagikan kepada
masing-masing anggota hanya salinan lembar butanya, tanpa kuota, provenance,
atau hasil anggota lain. Ikuti [alur agreement dan adjudikasi](README.md#windows-powershell)
setelah kedua penilai selesai. Hindari menimpa file kurator yang sudah diisi.

Tidak ada artikel atau lisensi yang sudah terverifikasi dari cloud. Akses
penerbit harus diperiksa di Windows sebelum memasukkan sumber ke manifest.

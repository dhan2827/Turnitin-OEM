# Academic V4 — persiapan pilot anotasi

`schema.json` menetapkan 180 slot sampling, terdiri dari 90 kategori
positif dan 90 kategori negatif. `templates/pairs.csv` memuat slot dan
kategori utama dengan kolom sumber serta cuplikan kosong. Kategori sampling
berfungsi untuk kurasi. Label akhir berasal dari dua anotator dan adjudikasi
sesuai [pedoman bahasa Indonesia](ANNOTATION_ID.md).

Skrip `pilot.py` menggunakan Python 3.10+ dan pustaka standar. File kerja
disimpan di `work/`, yang diabaikan Git. Benchmark checkpoint sebelumnya
tersedia di [dokumentasi diagnostik](../../tools/cross-encoder-diagnostic.md).

## Provenance dan lisensi

`source-leads.csv` berisi kanal pencarian jurnal, seluruhnya berstatus
`pending`. Akses penerbit dan DOI dalam pengujian cloud diblokir proxy.
`templates/sources.csv` belum berisi artikel terverifikasi. Jangan
menggunakan sumber hanya karena PDF dapat diunduh atau jurnal tercantum di
DOAJ. Jangan mengambil dokumen pengguna atau korpus dengan hak yang belum jelas.

1. Pilih artikel berbahasa Indonesia dari kanal tersebut. Buka halaman
   artikel dan versi PDF penerbit. Periksa lisensi yang dinyatakan untuk
   artikel dan versi tersebut. Pilot ini menerima CC BY 4.0 atau CC0 1.0.
   Periksa pengecualian terhadap materi pihak ketiga sebelum membuat cuplikan.
2. Salin hanya sumber yang sudah diperiksa ke `work/sources.csv`. Catat
   judul, penulis, tahun, penerbit, DOI bila ada, URL artikel, bentuk versi,
   lisensi beserta URL, URL bukti artikel, kutipan singkat pernyataan lisensi,
   ID pemeriksa, tanggal ISO, dan SHA256 file sumber yang dipakai. Terapkan
   atribusi dan catat perubahan pada cuplikan turunan di locator atau catatan
   kurator. Validator memeriksa kelengkapan catatan. Pemeriksa manusia
   memastikan lisensi benar-benar berlaku pada versi dan cuplikan tersebut.
3. Gunakan `source_id` untuk setiap artefak versi tertentu dan `work_id`
   yang sama untuk versi lain dari karya yang sama. Untuk tiap sisi pasangan,
   isi ID sumber, ID keluarga klaim, dan locator seperti halaman, bagian,
   paragraf, dan transformasi yang dilakukan. Parafrase yang ditulis kurator
   merujuk pada sumber asal dan dicatat sebagai turunan. Saat kedua sisi
   memakai satu karya, ulangi ID yang sama. Gunakan ID keluarga yang sama
   untuk variasi klaim, termasuk negasi dan perubahan hasil. Tandai sumber
   berbahasa Indonesia dengan `id`.

Prioritas model untuk tahap selanjutnya adalah IndoBERT-base dengan head baru,
lalu MiniLM/V1 sebagai pembanding setelah pemeriksaan provenance dan izin.
DistilBERT multilingual dan mDeBERTa adalah opsi cadangan. Paket ini hanya
menyiapkan dataset dan anotasi.

## Windows PowerShell

Jalankan dari folder backend `AntiKopas`:

```powershell
Set-Location .\dataset\academic_v4
New-Item -ItemType Directory -Path .\work
Copy-Item .\templates\sources.csv,.\templates\pairs.csv -Destination .\work
$inputs = @('--sources', '.\work\sources.csv', '--pairs', '.\work\pairs.csv')
python .\pilot.py validate @inputs --draft
```

Isi file kerja setelah verifikasi sumber. Impor CSV ke Excel dengan
encoding UTF-8, pemisah koma, dan tipe kolom **Text**. Simpan kembali sebagai
CSV UTF-8. Hindari membuka CSV berisi teks artikel dengan interpretasi formula.
Setelah semua slot terisi, hapus `--draft` untuk mewajibkan seluruh kuota
sampling. Pada batch kecil, `--draft` dapat digunakan pada perintah berikut.

```powershell
python .\pilot.py validate @inputs
python .\pilot.py blind @inputs --out .\work\blind.csv
Copy-Item .\work\blind.csv .\work\annotator_a.csv
Copy-Item .\work\blind.csv .\work\annotator_b.csv
```

Bagikan satu salinan buta kepada masing-masing anotator. Jangan membagikan
file sampling, sumber, split, atau hasil anotator lain. Umpan balik dan hasil
kappa dihitung sebelum adjudikasi. Nilai `null` untuk kappa berarti belum ada
penilaian bersama atau kappa tidak terdefinisi karena distribusi konstan.

```powershell
python .\pilot.py agreement @inputs --a .\work\annotator_a.csv --b .\work\annotator_b.csv --queue .\work\adjudication.csv
# Adjudikator mengisi kolom keputusan, ID pemeriksa, dan alasan di adjudication.csv.
python .\pilot.py finalize @inputs --a .\work\annotator_a.csv --b .\work\annotator_b.csv --adjudication .\work\adjudication.csv --out .\work\final_labels.csv
```

Skrip menggabungkan label manusia yang sama dan meminta adjudikasi untuk
selisih atau ketidakpastian. `quarantine` menahan pasangan yang tetap ambigu.
Distribusi akhir dilaporkan terpisah dari kuota sampling. Output baru tidak
menimpa file yang sudah ada.

## Group split dan leakage

```powershell
python .\pilot.py groups @inputs --out .\work\splits.csv
# Isi split yang sama untuk seluruh baris pada group_id yang sama.
python .\pilot.py validate @inputs --splits .\work\splits.csv --against ..\academic_v2\academic_train_v2.csv
```

Kelompok terhubung lewat versi karya, keluarga klaim, cuplikan identik,
atau kemiripan Jaccard ≥0,80 untuk 5-gram kata pada cuplikan minimal 10 kata.
Gunakan `--against` berulang untuk menemukan pasangan identik atau terbalik
serta cuplikan yang sama dalam dataset terdahulu. Tinjau semua ID yang
ditandai sebelum mengunci split. Heuristik ini tidak menjamin bahwa
parafrase dekat atau keluarga klaim yang salah ID ikut terdeteksi.
Kurator harus memeriksa kasus serupa secara manual dan memisahkan holdout
baru dari proses pengembangan. Pilot untuk menyamakan anotasi tidak
dianggap holdout independen.

Jalankan tes validator dengan `python -m unittest discover -s . -p "test_pilot.py"`
dari direktori ini.

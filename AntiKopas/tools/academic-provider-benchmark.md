# Uji penyedia sumber akademik

Aktifkan environment Python backend, hentikan pencarian lain yang memakai
kredensial yang sama, lalu jalankan dari root repo di PowerShell.

```powershell
.\AntiKopas\tools\Test-AcademicProviders.ps1 -Provider DOAJ
```

Ulangi untuk `OpenAIRE`, `Crossref`, atau `CORE`. Opsi `All` memakai satu
request OpenAlex sebagai pembanding dan satu request per penyedia tambahan.
Skrip memakai kueri tetap `pendidikan Indonesia`, tanpa Django scanning,
dokumen pengguna, pengunduhan PDF, ataupun model. Jeda sesuai petunjuk skrip
jika layanan menjawab 429 atau 503. Klasifikasi jurnal Indonesia hanya
menggunakan negara jurnal yang tercantum di metadata. Periksa kandidat dengan
negara kosong secara terpisah sebelum menarik kesimpulan cakupan.

Pengaturan pada `AntiKopas/.env`

- Pertahankan `SEMANTIC_SCHOLAR_ENABLED=False` selama investigasi 429.
- `OPENAIRE_ENABLED`, `DOAJ_ENABLED`, `CROSSREF_ENABLED`, dan `CORE_ENABLED`
  default ke `False`. Aktifkan satu per satu setelah memeriksa format respons,
  ketersediaan abstrak, kandidat unik, dan latensi kumulatif scan.
- `CROSSREF_MAILTO` adalah kontak operasional untuk polite pool. `CORE_API_KEY`
  opsional. Jika akses publik CORE menolak request, pertahankan provider
  nonaktif sampai akses resmi tersedia.
- Jeda reservasi bersama pada satu host adalah 2 detik untuk OpenAIRE, DOAJ,
  dan Crossref, serta 10 detik untuk CORE. Nilai ini adalah batas aplikasi.
  Periksa ketentuan atau kuota akun sebelum aktivasi.

Pertahankan atribusi pada karya melalui judul, penulis, dan DOI. Saat
membagikan metadata, catat penyedia asal (OpenAIRE Graph, DOAJ, Crossref, atau
CORE) dan ikuti ketentuan penyedianya. Lisensi metadata dan lisensi artikel
dapat berbeda. Metadata Crossref dapat memuat abstrak dengan hak cipta
penerbit, dan artikel yang diindeks DOAJ, CORE, atau OpenAIRE mengikuti
lisensi karya masing-masing. Jangan menjadikan URL teks penuh saja sebagai
bukti bahwa PDF boleh diunduh atau didistribusikan ulang.

- [OpenAIRE Graph](https://graph.openaire.eu/docs/apis/terms/)
- [DOAJ API](https://doaj.org/api/swagger.json)
- [Crossref REST API](https://www.crossref.org/documentation/retrieve-metadata/rest-api/)
- [CORE V3](https://api.core.ac.uk/docs/v3)

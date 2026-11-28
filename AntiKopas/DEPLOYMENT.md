# Deployment AntiKopas pada satu host

Jalankan Django melalui server ASGI/WSGI di belakang reverse proxy HTTPS. Arahkan `/api/`, `/media/`, dan `/admin/` ke Django. Layani hasil build frontend dan berkas `collectstatic` dari direktori publik khusus. Upload dan PDF harus melewati pemeriksaan kepemilikan di Django. Kecualikan respons API, media, dan admin dari cache proxy. Sesuaikan batas upload proxy untuk file hingga 25 MiB ditambah overhead multipart, dan beri waktu untuk analisis berdurasi beberapa menit.

## Konfigurasi produksi

- Isi `DJANGO_DEBUG=False`, `DJANGO_SECRET_KEY` dengan nilai acak stabil, dan `DJANGO_ALLOWED_HOSTS` dengan nama host yang diizinkan. Gunakan `DJANGO_HTTPS_ENABLED=True` setelah TLS siap. Pengaturan ini mengamankan cookie sesi dan CSRF. `DJANGO_SSL_REDIRECT` mengikuti pengaturan HTTPS kecuali ditimpa.
- Gunakan `DJANGO_HSTS_SECONDS` setelah HTTPS teruji. Defaultnya `0`. `DJANGO_HSTS_INCLUDE_SUBDOMAINS` dan `DJANGO_HSTS_PRELOAD` default `False`. Aktifkan keduanya hanya setelah semua subdomain siap dan operator menerima konsekuensi preload.
- Gunakan satu origin jika memungkinkan. Untuk origin terpisah, batasi `CORS_ALLOWED_ORIGINS` dan `DJANGO_CSRF_TRUSTED_ORIGINS` pada origin HTTPS yang diperlukan. Setel `VITE_API_URL` saat build frontend jika API memakai origin berbeda.
- Django menerima skema HTTPS dari server ASGI/WSGI. Pada Uvicorn, gunakan `--proxy-headers --forwarded-allow-ips=<alamat-proxy>` dengan alamat proxy yang eksplisit dan bind backend ke jaringan privat atau loopback. Proxy harus mengganti header forwarding dari klien dengan nilai yang benar. Pilihan WSGI harus menyediakan `wsgi.url_scheme=https` melalui konfigurasi proxy/server yang setara. Pengalihan di Django memerlukan skema yang benar agar terhindar dari loop.
- Produksi menggunakan SMTP. Isi `DJANGO_EMAIL_HOST`, `DJANGO_EMAIL_PORT` bila diperlukan, `DJANGO_EMAIL_USER`, `DJANGO_EMAIL_PASSWORD` melalui secret hosting, dan `DJANGO_DEFAULT_FROM_EMAIL`. Default host dan pengirim lokal adalah placeholder konfigurasi. Gunakan `DJANGO_EMAIL_USE_TLS` untuk STARTTLS atau `DJANGO_EMAIL_USE_SSL` untuk TLS implisit. Uji pengiriman dari hosting yang sebenarnya. Development memakai backend console.
- Jalankan `python manage.py check --deploy` dengan environment produksi sebelum membuka akses publik. Periksa juga TLS, pengiriman email, batas konkurensi request, dan aturan firewall dari sisi hosting.

## SQLite privat

`ACADEMIC_CANDIDATE_SNAPSHOT_PATH` menunjuk ke berkas snapshot sekaligus koordinator Semantic Scholar. Defaultnya `AntiKopas/.candidate-snapshots/snapshots.sqlite3`. Gunakan path absolut yang sama di semua worker. `ACADEMIC_PUBLIC_ROOTS` menerima direktori publik tambahan yang dipisah dengan `:` pada Linux atau `;` pada Windows. Path diselesaikan sebelum pemeriksaan direktori publik dan sebelum akses.

| Lingkungan | Contoh path | Penyimpanan |
|---|---|---|
| Linux/VPS | `/var/lib/antikopas/snapshots.sqlite3` | Disk lokal persisten, direktori privat milik akun layanan |
| Windows | `C:/ProgramData/AntiKopas/snapshots.sqlite3` | ACL direktori untuk akun layanan |
| Docker | `/var/lib/antikopas/snapshots.sqlite3` | Mount volume persisten pada seluruh direktori `/var/lib/antikopas` dan beri izin tulis kepada UID layanan |

Letakkan berkas dan sidecar SQLite di luar web root, static, media, dan checkout jika memakai path kustom. Pada Linux gunakan direktori mode `0700` dan berkas mode `0600`. Lindungi direktori induk dari perubahan oleh pengguna lain. Gunakan disk lokal pada satu host; beberapa host dan filesystem jaringan berada di luar cakupan uji ini. Pertahankan volume serta secret dan akun yang stabil saat redeploy agar snapshot tetap cocok. Database aplikasi dan penyimpanannya dikelola secara terpisah.

TTL cache hasil pencarian dan snapshot lengkap default 24 jam. Hasil kosong yang valid default 60 detik. Fallback snapshot lengkap dibatasi maksimal 7 hari. Batas default 256 entri dan 32 MiB payload. Seluruh pengaturan tersedia di [.env.example](.env.example). Limiter memakai SQLite juga ketika TTL snapshot disetel nol. Jika SQLite tidak dapat diakses, pencarian Semantic Scholar tanpa cache gagal tertutup dan fallback yang tersedia tetap dapat dipakai. Gunakan jam sistem yang tersinkron di host.

Jalankan satu proses `python manage.py cleanup_history --watch` untuk deployment WSGI/ASGI. Jalankan sebagai layanan terkelola dengan konfigurasi database, media, dan snapshot yang sama. Worker otomatis hanya dimulai oleh `runserver`.

## Privasi operasional

Respons pengguna menyajikan sumber, cakupan kemiripan, dan status pencarian umum. Simpan log developer secara privat. Judul serta cuplikan pencarian tetap dikirim ke penyedia sesuai fitur pencarian, dan teks untuk pembandingan semantik dikirim ke layanan embedding. Tetapkan kebijakan penggunaan dan akses log sebelum menerima dokumen pengguna.

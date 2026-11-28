# Pedoman anotasi Academic V4

Baca kedua cuplikan dalam satu baris. Tentukan hubungan klaim utama berdasarkan
subjek, populasi, kondisi, metode, angka, hasil, arah pengaruh, kepastian, dan
ruang lingkup yang tertulis. Jangan menebak konteks atau maksud penulis.
Jika cuplikan tidak cukup, tandai ketidakpastian dan jelaskan bagian yang hilang.

## Empat kolom penilaian

| Kolom | Nilai | Aturan |
|---|---|---|
| `substantive_similarity` | `match`, `nonmatch`, `uncertain` | `match` untuk klaim substansial yang sama, termasuk salinan dan parafrase. Perubahan material pada klaim utama berarti `nonmatch`. Pilih `uncertain` jika maknanya tidak dapat ditentukan dari cuplikan. Formula umum tanpa klaim spesifik tidak cukup untuk `match`. |
| `citation_a`, `citation_b` | `explicit`, `absent`, `unclear` | Nilai per sisi. `explicit` jika atribusi yang terlihat melingkupi klaim itu, `absent` jika teks cukup jelas dan atribusi tidak terlihat, `unclear` jika penanda, lingkup, atau konteksnya meragukan. Nama/tahun administratif dan nomor halaman tidak otomatis sitasi. |
| `evidence_eligibility` | `eligible`, `ineligible`, `uncertain` | Apakah kedua cuplikan cukup lengkap dan mengandung materi klaim yang dapat ditinjau sebagai pembanding? Pasangan negatif dapat `eligible` jika kedua klaim jelas. Templat, header, footer, daftar pustaka, dan teks administratif saja `ineligible`. Sitasi sendiri tidak menentukan kelayakan bukti. |

Isi `secondary_categories` jika ada kategori tambahan dari `schema.json`,
dipisahkan `|`. Gunakan `notes` untuk alasan singkat, khususnya `uncertain`
atau `unclear`. Simpan catatan lokal dan hindari informasi yang tidak
diperlukan. Pertahankan `pair_id`, `text_a`, dan `text_b`.

## Contoh latihan buatan

Contoh di bawah hanya untuk menyamakan pedoman. Keluarkan dari ke-180 pasangan pilot.

| Cuplikan A | Cuplikan B | Kesamaan / sitasi A,B / kelayakan |
|---|---|---|
| Umpan balik mingguan menaikkan nilai membaca 8 poin pada siswa kelas VII. | Umpan balik mingguan menaikkan nilai membaca 8 poin pada siswa kelas VII. | `match / absent,absent / eligible` — exact copy. |
| Pada siswa kelas VII, umpan balik mingguan meningkatkan nilai membaca sebesar 8 poin. | Pada siswa kelas VII, umpan balik per minggu meningkatkan nilai membaca sebesar delapan poin. | `match / absent,absent / eligible` — near copy. |
| Siswa kelas VII yang mendapat umpan balik mingguan mencatat kenaikan nilai membaca 8 poin (Sari, 2021). | Skor literasi murid tingkat tujuh bertambah delapan angka setelah evaluasi diberikan setiap pekan. | `match / explicit,absent / eligible` — parafrase. Anotasi sitasi tetap terpisah. |
| Umpan balik mingguan menaikkan nilai membaca siswa kelas VII sebanyak 8 poin. | Nilai membaca siswa kelas VII turun 8 poin setelah umpan balik mingguan. | `nonmatch / absent,absent / eligible` — kontradiksi dan arah pengaruh. |
| Program membaca meningkatkan skor siswa sekolah dasar sebesar 8 poin. | Program membaca meningkatkan skor mahasiswa sebesar 3 poin. | `nonmatch / absent,absent / eligible` — populasi dan hasil berbeda. |
| Penelitian ini menggunakan metode deskriptif. | Penelitian ini menggunakan metode deskriptif. | `nonmatch / absent,absent / ineligible` — formula generik tanpa klaim pembeda meskipun kata sama. |
| Perubahan itu signifikan setelah intervensi [4]. | Peningkatan literasi signifikan setelah pelatihan membaca. | `uncertain / unclear,absent / uncertain` — objek intervensi dan lingkup penanda belum jelas. |

Anotator A dan B bekerja sendiri, tanpa melihat kuota, label satu sama lain,
atau pembagian data. Adjudikator memeriksa semua selisih dan setiap label
ambigu, lalu mengisi keputusan dan alasan. Jika tetap tidak dapat diputuskan,
pertahankan label ambigu. Skrip akan menandai pasangan itu sebagai
`quarantine`. Keputusan manusia boleh menggeser distribusi akhir dari 90/90.

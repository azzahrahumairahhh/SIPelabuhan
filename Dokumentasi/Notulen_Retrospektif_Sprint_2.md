# Notulen Sprint Review dan Retrospektif Sprint 2

**Proyek:** SIPelabuhan - Dashboard Analisis Sentimen Ulasan Penumpang Pelabuhan Ferry Batam  
**Sprint:** Sprint 2  
**Tanggal:** 5 Desember 2026  
**Peserta:** Fariz Zikri Pohan  
**Fasilitator:** Fariz Zikri Pohan

## 1. Tujuan Pertemuan

Meninjau hasil Sprint 2, memvalidasi fitur frontend yang telah diimplementasikan, mencatat kendala, dan menetapkan tindakan awal menuju Sprint 3.

## 2. Hasil Sprint Review

| Backlog | Hasil Review | Status |
|---|---|---|
| Layout dan Navigasi Dashboard | Sidebar, menu halaman, tema terang, serta navigasi desktop dan mobile telah diimplementasikan | Selesai |
| Visualisasi dan Insight Dashboard | KPI, grafik popularitas, rating vs volume, tren ulasan, sentimen per pelabuhan, serta insight data telah tampil | Selesai |
| Filter dan KPI Dashboard | Filter pelabuhan, periode relatif, dan kategori sentimen berhasil memengaruhi ringkasan dan visualisasi | Selesai |
| Validasi Sprint 2 | AT-01 sampai AT-09 telah lulus dalam pengujian lokal | Selesai |
| Dataset hasil scraping terbaru | Belum dipreprocessing dan belum digunakan dashboard | Dilanjutkan Sprint 3 |

## 3. Ringkasan Pengujian

- Navigasi sidebar seluruh halaman dapat dibuka.
- Dashboard dan filter pelabuhan, periode, serta sentimen berjalan.
- Pencarian Data Ulasan berhasil menampilkan data relevan.
- WordCloud dan Heatmap berhasil ditampilkan.
- Prediksi SVM berhasil memproses contoh ulasan dan menampilkan probabilitas.
- Halaman Evaluasi Model menampilkan metrik dan confusion matrix.
- Tombol Segarkan Tampilan memuat ulang halaman tanpa error.
- Tampilan mobile berhasil menggunakan hamburger untuk membuka dan menutup sidebar.

Dokumen rinci pengujian: `Dokumentasi/Validasi_Sprint_2.md`.

## 4. Retrospektif Stop - Start - Continue

| Stop | Start | Continue |
|---|---|---|
| Mengubah fitur langsung di branch `main` tanpa bukti uji dan review silang | Membuat branch dan pull request untuk perubahan fitur berikutnya | Menggunakan GitHub Project untuk memantau backlog dan status pekerjaan |
| Menganggap data scraping langsung dapat digunakan sebagai data dashboard | Menjalankan validasi raw data, preprocessing, evaluasi model, lalu integrasi bertahap | Membagi tugas berdasarkan PIC dan mencatat hasil pada dokumentasi proyek |
| Menandai fitur selesai tanpa screenshot bukti | Menyimpan screenshot dan hasil uji pada setiap acceptance testing | Menggunakan acceptance criteria sebagai syarat penyelesaian backlog |

## 5. Action Items Sprint 3

| No | Action Item | PIC | Target |
|---|---|---|---|
| 1 | Menyimpan screenshot AT-01 sampai AT-09 sebagai lampiran pengujian | Fariz | Awal Sprint 3 |
| 2 | Preprocessing dataset hasil scraping terbaru dan mencatat jumlah data sebelum/sesudah proses | Fariz | Sprint 3 |
| 3 | Melatih serta mengevaluasi ulang model SVM dengan dataset terbaru | Fariz | Sprint 3 |
| 4 | Menjalankan functional testing lanjutan dan dokumentasi bug | Fariz | Sprint 3 |
| 5 | Melakukan user testing/usability setelah fitur dan data terbaru terintegrasi | Tim PBL | Sprint 3 |

## 6. Kesimpulan

Sprint 2 menuntaskan implementasi utama frontend dan validasi fungsional awal aplikasi. Fokus Sprint 3 adalah kualitas data dan model: dataset hasil scraping tim harus diproses, model dievaluasi ulang, dan hasilnya diintegrasikan ke dashboard sebelum pengujian pengguna dilakukan.

> Catatan: Notulen ini disusun berdasarkan hasil pengujian Sprint 2 oleh Fariz Zikri Pohan. Peer review independen pada Pull Request tetap diperlukan sebelum perubahan di-merge.

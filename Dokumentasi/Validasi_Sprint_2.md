# Validasi Sprint 2 - SIPelabuhan

**Sprint:** Sprint 2  
**Fokus:** Implementasi frontend dashboard, visualisasi data, navigasi, filter, dan integrasi fitur analisis.  
**Tanggal validasi:** 5 Desember 2026  
**Pelaksana:** Tim PBL SIPelabuhan

## 1. Bukti Integrasi Awal

| Pemeriksaan | Metode | Hasil | Status |
|---|---|---|---|
| Sintaks aplikasi | `python -m py_compile app.py` | Tidak ada error sintaks | Lulus |
| Server Streamlit | Menjalankan `streamlit run app.py --server.headless true --server.port 8504` | Server aktif | Lulus |
| Health check | Membuka `http://localhost:8504/_stcore/health` | Respons `ok` | Lulus |
| Halaman utama | Membuka `http://localhost:8504` | Respons HTTP 200 | Lulus |
| Data dashboard | Membaca `data/processed/final_dataset.csv` | Dataset tersedia: 2.875 ulasan | Lulus |
| Model SVM | Memuat model dan vectorizer dari folder `data/models` | Perlu diuji kembali melalui halaman Prediksi SVM | Uji manual |

> Catatan: dashboard saat ini masih menggunakan `final_dataset.csv` yang sudah tersedia. Dataset hasil scraping terbaru belum dipakai sebelum menjalani preprocessing dan pelatihan/evaluasi ulang model.

## 2. Matriks Acceptance Testing

| ID | Fitur / Acceptance Criteria | Langkah Uji | Hasil yang Diharapkan | Status | Bukti |
|---|---|---|---|---|---|
| AT-01 | Navigasi sidebar | Klik tiap menu: Visualisasi Data, Data Ulasan, WordCloud & Heatmap, Prediksi Sentimen, Evaluasi Model | Halaman berpindah sesuai menu tanpa error | **Lulus** | Semua menu sidebar dapat diklik dan halaman Evaluasi Model dapat dibuka |
| AT-02 | Dashboard utama | Buka Visualisasi Data | KPI, grafik popularitas, rating vs volume, tren, sentimen, dan topik aspek tampil | **Lulus** | Dashboard menampilkan KPI 2.875 ulasan, rating, distribusi sentimen, dan grafik |
| AT-03 | Filter pelabuhan | Pilih satu/lebih pelabuhan lalu klik Terapkan Filter | KPI dan grafik hanya menggunakan data pelabuhan terpilih | **Lulus** | Filter pelabuhan Batam Centre dan Harbour Bay berhasil diterapkan |
| AT-04 | Filter periode dan sentimen | Ubah periode dan kategori sentimen | Data/grafik berubah sesuai pilihan filter | **Lulus** | Filter 11 bulan lalu menghasilkan 7 ulasan; filter 5 bulan lalu + NEGATIF menghasilkan 3 ulasan |
| AT-05 | Data Ulasan dan pencarian | Buka Data Ulasan, cari kata kunci misalnya `antre` | Tabel menampilkan ulasan yang memuat kata kunci | **Lulus** | Pencarian kata `antre` menampilkan 12 ulasan yang relevan |
| AT-06 | WordCloud dan Heatmap | Buka WordCloud & Heatmap | Awan kata dan heatmap keluhan dapat ditampilkan | **Lulus** | WordCloud kata dominan dan heatmap distribusi keluhan tampil tanpa error |
| AT-07 | Prediksi SVM | Masukkan teks ulasan, contoh: `antrean loket lama dan ruang tunggu panas` | Sistem menampilkan kelas sentimen dan probabilitas | **Lulus** | Teks diuji dan diprediksi **NEGATIF**; probabilitas Negatif 47,8%, Netral 36,5%, Positif 15,7% tampil |
| AT-08 | Evaluasi model | Buka Evaluasi Model | Accuracy, precision, recall, F1-score, dan confusion matrix tampil dari file evaluasi | **Lulus** | Metrik akurasi 73,8%, precision 70,9%, recall 73,8%, F1-score 72,0%, dan matriks konfusi tampil |
| AT-09 | Segarkan Tampilan | Klik tombol Segarkan Tampilan | Cache dimuat ulang tanpa error dan halaman kembali tampil | **Lulus** | Halaman dashboard dimuat ulang dan tetap tampil normal. Tampilan/data tidak berubah karena belum ada perubahan pada file dataset atau model |

## 3. Pengujian Khusus Bidang Proyek

| ID | Pengujian | Cara Pelaksanaan | Kriteria Lulus | Status |
|---|---|---|---|---|
| KS-01 | Kompatibilitas web | Uji aplikasi pada Chrome, Edge, dan Firefox | Layout, navigasi, grafik, dan input tampil normal | **Lulus** |
| KS-02 | Responsivitas | Uji melalui mode perangkat seluler di browser | Sidebar berubah menjadi navigasi kecil dan konten tidak terpotong | **Lulus:** hamburger tampil dan sidebar dapat dibuka/tutup pada layar mobile |
| KS-03 | Konsistensi data | Bandingkan total dashboard dengan jumlah baris dataset terfilter | Nilai total sesuai hasil filter aktif | Belum diuji manual |
| KS-04 | Uji inferensi SVM | Uji minimal satu kalimat positif, netral, dan negatif | Sistem dapat memproses teks dan menampilkan hasil prediksi | **Lulus awal:** satu kalimat keluhan berhasil diproses dan menghasilkan prediksi negatif; uji tiga kelas dilanjutkan pada Sprint 3 |
| KS-05 | Pembaruan dataset | Jalankan preprocessing pada hasil scraping terbaru sebelum dipakai aplikasi | Dataset final baru tersimpan dan dapat dipakai tanpa merusak versi sebelumnya | Belum dikerjakan |

## 4. Bug Log dan Tindak Lanjut

| ID | Temuan | Prioritas | Tindakan | Status |
|---|---|---|---|---|
| BUG-01 | Dataset hasil scraping terbaru belum masuk dashboard karena belum dipreprocessing | Tinggi | Jalankan preprocessing, validasi hasil, simpan versi dataset, lalu latih/evaluasi model ulang bila diperlukan | Backlog Sprint 2 |
| BUG-02 | Acceptance test visual di berbagai browser dan perangkat belum memiliki bukti screenshot | Sedang | Jalankan pengujian KS-01 dan KS-02, lalu simpan bukti | Belum dikerjakan |
| BUG-03 | Hasil prediksi, WordCloud, Heatmap, dan evaluasi belum divalidasi manual pada UI terbaru | Sedang | Jalankan AT-06 sampai AT-08 dan catat hasil aktual | Belum dikerjakan |

## 5. Sprint Review

### Yang sudah selesai

- Redesign frontend SIPelabuhan dengan tema terang dan sidebar navigasi.
- Halaman Visualisasi Data, Data Ulasan, WordCloud & Heatmap, Prediksi Sentimen, dan Evaluasi Model tersedia dalam satu aplikasi Streamlit.
- Aplikasi dapat dijalankan dan health check lokal berhasil.
- Dashboard membaca dataset hasil preprocessing yang tersedia dan menampilkan visualisasi berbasis data tersebut.
- Seluruh acceptance test frontend AT-01 sampai AT-09 telah lulus pada pengujian lokal.

### Yang belum selesai

- Mengolah dataset hasil scraping terbaru sebagai sumber data dashboard.
- Menjalankan uji kompatibilitas lintas browser dan perangkat seluler serta menyimpan screenshot bukti uji.
- Menguji kompatibilitas browser dan tampilan perangkat seluler.
- Mengevaluasi ulang model memakai dataset terbaru, khususnya performa kelas netral dan negatif.

## 6. Sprint 2 Retrospective (Stop - Start - Continue)

| Stop | Start | Continue |
|---|---|---|
| Mengubah tampilan atau data langsung di branch `main` tanpa bukti pengujian | Membuat branch per fitur dan pull request sebelum merge | Menggunakan GitHub Project sebagai pencatatan backlog dan status pekerjaan |
| Menganggap data scraping langsung siap untuk dashboard | Menjalankan pipeline: validasi raw data -> preprocessing -> evaluasi -> integrasi aplikasi | Membagi pekerjaan sesuai PIC dan melakukan review silang |
| Menulis status selesai tanpa screenshot atau hasil uji | Menyimpan bukti screenshot dan hasil uji dalam Dokumentasi | Memakai acceptance criteria sebagai acuan penyelesaian backlog |

## 7. Action Items Menuju Sprint 3

1. Tim: menyimpan screenshot AT-01 sampai AT-09 sebagai lampiran bukti pengujian.
2. Tim: preprocessing dataset hasil scraping terbaru, menyimpan dataset final versi baru, dan mencatat perbandingan jumlah data sebelum/sesudah pembersihan.
3. Tim: pelatihan dan evaluasi ulang SVM setelah dataset baru tervalidasi.
4. Tim: melakukan uji kompatibilitas Chrome, Edge, Firefox, dan tampilan layar sempit.

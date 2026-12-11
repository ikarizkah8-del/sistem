# Referensi Khusus: Isolation Forest & LOF dengan Ambang Berbasis FPR / Kontaminasi

Semua referensi di bawah **open access** dan link PDF-nya sudah saya uji
(merespons 200, file terunduh). Semuanya memakai Isolation Forest dan/atau Local
Outlier Factor, serta menetapkan ambang deteksi lewat parameter `contamination`
atau persentil skor anomali — mekanisme yang sama dengan `fpr_options()` dan
`b["thresholds"]` di `app.py`.

Catatan penting soal istilah: pada scikit-learn, `contamination = α` membuat model
menandai tepat proporsi α data sebagai anomali. Kalau model dilatih **hanya dengan
trafik normal**, maka α itu persis sama dengan **target FPR** — inilah jembatan
antara "ambang 5%/1%" di sistem ini dan parameter `contamination` di jurnal-jurnal
berikut.

---

## 1. ⭐ Paling pas: Isolation Forest, ambang persentil ke-5, dan perbandingan 1% vs 5% vs 10%

**Nugroho, K. A., Hariguna, T., & Barkah, A. S. (2025).** Deteksi anomali trafik
jaringan dan aktivitas pengguna menggunakan Isolation Forest untuk meningkatkan
keamanan jaringan. *Jurnal Pendidikan dan Teknologi Indonesia (JPTI), 5*(5),
1365–1376.

- DOI: https://doi.org/10.52436/1.jpti.790
- Halaman artikel: https://jpti.journals.id/index.php/jpti/article/view/790
- **PDF ✅: https://jpti.journals.id/index.php/jpti/article/download/790/478**
- Lisensi: CC BY 4.0 · p-ISSN 2775-4227, e-ISSN 2775-4219

Kenapa ini referensi terkuat untuk skripsi Anda:
- Berbahasa Indonesia, Isolation Forest, dataset **CICIDS 2017**, dan model
  **dilatih hanya dengan data normal** — persis desain sistem Anda.
- Ambang ditetapkan pada **persentil ke-5** dari distribusi skor anomali, dengan
  `contamination = 0.05`. Hasilnya **FPR 0,97%** (akurasi 86,50%, presisi 83,86%).
- **Membahas langsung kenapa 5% dan bukan 1% atau 10%**: penulis menyatakan bahwa
  jika ambang diturunkan ke 1% model menjadi terlalu konservatif sehingga banyak
  anomali lolos dan recall turun, sedangkan jika dinaikkan ke 10% recall naik
  tetapi false positive melonjak drastis.
- Juga menyebut **alert fatigue** sebagai alasan FPR harus rendah.

> Sitasi siap pakai: "Penetapan ambang pada persentil ke-5 skor anomali Isolation
> Forest dipilih karena ambang 1% membuat model terlalu konservatif sehingga
> recall turun, sementara ambang 10% melonjakkan jumlah false positive
> (Nugroho dkk., 2025)."

## 2. Isolation Forest **dan** LOF dengan contamination = 0,01 (setara target FPR 1%)

**Harrou, F., Bouyeddou, B., Dairi, A., & Sun, Y. (2024).** Exploiting
autoencoder-based anomaly detection to enhance cybersecurity in power grids.
*Future Internet, 16*(6), 184.

- DOI: https://doi.org/10.3390/fi16060184
- Halaman jurnal: https://www.mdpi.com/1999-5903/16/6/184
- **PDF ✅: https://www.mdpi.com/1999-5903/16/6/184/pdf** · CC BY 4.0

Kenapa relevan: membandingkan Isolation Forest, **Local Outlier Factor**,
One-Class SVM, dan Elliptical Envelope, dan keduanya (IF maupun LOF) disetel
dengan **contamination rate = 0,01**, yaitu sisi "ketat" 1% dari ambang yang Anda
uji. LOF dipakai dengan `novelty = True` (dilatih pada data normal), IF dengan 150
estimator. Berguna sebagai bukti bahwa 1% adalah setelan yang lazim dipakai di
jurnal, dan bahwa IF serta LOF memakai mekanisme ambang yang sama.
Catatan: domainnya smart grid, bukan DDoS — pakai untuk membenarkan **setelan
ambangnya**, bukan sebagai pembanding angka deteksi.

## 3. Isolation Forest, LOF, dan One-Class SVM dilatih hanya pada trafik normal

**Alhajahmad, B. (2026).** Learning from the normal: Anomaly-based intrusion
detection using Isolation Forest, LOF, and One-Class SVM. *Süleyman Demirel
Üniversitesi Fen Bilimleri Enstitüsü Dergisi, 30*(1), 29–42.

- DOI: https://doi.org/10.19113/sdufenbed.1703191
- **PDF ✅: https://dergipark.org.tr/tr/download/article-file/4887582**

Kenapa relevan: protokol *novelty detection* yang identik dengan sistem Anda —
model dilatih **hanya pada trafik benign**, lalu diuji pada data campuran, dengan
dua dataset **NSL-KDD dan CIC-IDS2017**. Setelan ambangnya `contamination = 0.02`
untuk IF, `nu = 0.02` untuk OC-SVM, dan LOF dengan `n_neighbors = 20,
novelty = True`. LOF unggul di CIC-IDS2017 (F1 0,9890) karena menangkap pola
*burst flow* khas trafik DDoS, sedangkan IF dinilai lebih cocok pada skenario yang
memprioritaskan penekanan false positive.
Catatan jujur: paper ini memakai 2%, **bukan** 5% atau 1%, dan tidak
mengkalibrasi ambang ke target FPR tertentu. Pakai untuk membenarkan **desain
"latih pada normal saja" dan perbandingan IF vs LOF**.

## 4. Perbandingan IF vs LOF dengan FPR dilaporkan eksplisit per algoritma

**Prabowo, A. O., Arrizki, D. J., Pratomo, B. A., Fajar, A. I., Wijaya, K. B.,
Studiawan, H., Shiddiqi, A. M., & Othman, S. H. (2026).** Evaluation of
anomaly-based network intrusion detection systems with unclean training data for
low-rate attack detection. *Journal of Cybersecurity and Privacy, 6*(1), 14.

- DOI: https://doi.org/10.3390/jcp6010014
- Halaman jurnal: https://www.mdpi.com/2624-800x/6/1/14
- **PDF ✅: https://www.mdpi.com/2624-800x/6/1/14/pdf** · CC BY 4.0

Kenapa relevan: membandingkan LSTM, Autoencoder, Isolation Forest, LOF, dan
OC-SVM dengan **FPR dilaporkan berdampingan per algoritma** di tabel lampiran.
Pada data latih bersih, LOF mencatat FPR 0,0409 dan Isolation Forest 0,0600 —
angka yang dekat dengan rezim 5% yang Anda pakai. Studi ini juga menguji efek
**kontaminasi data latih** (trafik jahat ikut terbawa saat pengambilan data,
noise 0,05% hingga di bawah 1%) terhadap FPR, jadi cocok untuk bagian keterbatasan.
Bonus: penulisnya dari ITS Surabaya dan UTM, memudahkan jika pembimbing meminta
rujukan dari peneliti Indonesia.

## 5. Dasar metodologis: bagaimana menetapkan nilai `contamination` / ambang

**Perini, L., Bürkner, P.-C., & Klami, A. (2023).** Estimating the contamination
factor's distribution in unsupervised anomaly detection. *Proceedings of the 40th
International Conference on Machine Learning (ICML), PMLR 202*, 27668–27679.

- **PDF ✅: https://proceedings.mlr.press/v202/perini23a/perini23a.pdf**
- Versi arXiv ✅: https://arxiv.org/pdf/2210.10487

Kenapa relevan: menjelaskan bahwa praktik baku pada deteksi anomali tanpa label
adalah **mengambang skor sehingga proporsi data yang ditandai sama dengan faktor
kontaminasi**, dan bahwa nilai faktor itu biasanya ditetapkan manual karena belum
ada metode penaksir yang baik. Ini pembenaran metodologis bahwa **α (5% atau 1%)
memang harus dipilih di muka oleh peneliti**, bukan dihasilkan otomatis oleh
algoritma. Dipakai di bab metodologi untuk menjawab "kenapa nilai ambang
ditentukan peneliti".
Catatan: ini **prosiding konferensi** (ICML), bukan jurnal. Kalau pembimbing hanya
menerima jurnal, cukup pakai referensi 1–4.

---

## Ringkasan: nilai ambang yang dipakai tiap referensi

| Referensi | Algoritma | Nilai ambang / kontaminasi | FPR yang dilaporkan |
|---|---|---|---|
| Nugroho dkk. (2025) | Isolation Forest | persentil ke-5 (`contamination = 0.05`); bandingkan 1%, 5%, 10% | 0,97% |
| Harrou dkk. (2024) | IF + **LOF** + OC-SVM + EE | `contamination = 0.01` (1%) | kualitatif ("minimal false positives") |
| Alhajahmad (2026) | IF + **LOF** + OC-SVM | `contamination = 0.02`, `nu = 0.02` | lewat confusion matrix |
| Prabowo dkk. (2026) | IF + **LOF** + OC-SVM + AE + LSTM | kontaminasi data latih 0,05%–<1% | LOF 4,09%; IF 6,00% (data bersih) |
| Perini dkk. (2023) | umum (IF, LOF, dll.) | faktor kontaminasi ditaksir Bayesian | — |

### Catatan verifikasi
- Metadata referensi 1–4 saya ambil dari Crossref **dan** dicocokkan dengan teks
  PDF-nya langsung (judul, penulis, volume, nomor, halaman, nilai `contamination`,
  dan angka FPR dibaca dari isi PDF).
- Daftar penulis referensi 1 saya ambil dari halaman judul PDF (tiga penulis);
  metadata Crossref-nya hanya mencantumkan penulis pertama. Pakai versi PDF.
- Semua link PDF di atas sudah diuji dan merespons 200.
- Belum saya temukan jurnal yang memakai **LOF** dengan ambang dikalibrasi tepat ke
  target FPR 5% **dan** 1% sekaligus; yang tersedia adalah LOF dengan
  `contamination` 1% (ref. 2) atau 2% (ref. 3). Untuk sisi 5%-nya, referensi 1
  (Isolation Forest) adalah yang paling eksplisit.

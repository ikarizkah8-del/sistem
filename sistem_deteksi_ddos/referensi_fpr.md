# Referensi 5 Tahun Terakhir (2021–2026): Dasar Pemilihan Ambang FPR 5% dan 1%

Referensi pendukung untuk sistem deteksi DDoS ini, yang mengkalibrasi ambang skor
anomali pada target FPR tetap (lihat `app.py`: `SET["fpr"] = 0.05`, `fpr_options()`,
`b["thresholds"]`). Semua entri di bawah **open access / bisa diunduh gratis**.

Status link: tanda ✅ = link PDF sudah saya uji dan merespons 200 (file terunduh).
Tanda ⚠️ = halaman menolak pengunduh otomatis, tetapi bisa dibuka/diunduh lewat
browser biasa.

---

## 1. Ambang bersertifikat pada target FPR, dengan α = 1% sebagai setelan utama

**Alshammari, M. (2026).** Certified operating points for deep network intrusion
detectors: Finite-sample false-alarm control and precision guarantees under
base-rate uncertainty. *Mathematics, 14*(23), 4321.

- DOI: https://doi.org/10.3390/math14234321
- Halaman jurnal: https://www.mdpi.com/2227-7390/14/23/4321
- **PDF ✅: https://www.mdpi.com/2227-7390/14/23/4321/pdf**

Kenapa relevan: ini referensi paling langsung untuk pertanyaan "kenapa ambang
ditetapkan dari FPR". Penulis menyatakan bahwa dalam operasi nyata *binding
constraint*-nya adalah laju alarm palsu, dan memakai kerangka Neyman–Pearson:
kesalahan tipe I (yaitu FPR) dikendalikan pada taraf α lebih dulu, baru daya
deteksi dimaksimalkan. Ambangnya ditetapkan lewat statistik urutan bergaya
Clopper–Pearson pada taraf α dengan tingkat keyakinan δ₀ (contoh di Corollary 2:
α = 0,01 dan δ₀ = 0,05). Hasilnya: aturan bersertifikat hanya melanggar target
FPR pada 1,0%–6,8% penarikan sampel, sementara kuantil empiris biasa melanggar
31%–54%.

> Sitasi siap pakai: "Ambang deteksi ditetapkan dari target FPR karena pada
> kondisi operasional laju alarm palsu adalah kendala pengikat, sehingga
> kesalahan tipe I dikendalikan lebih dulu pada taraf α sebelum daya deteksi
> dimaksimalkan (Alshammari, 2026)."

## 2. Protokol target-FPR dengan α = 0,001 / 0,01 / 0,05 pada IDS

**Ha, Y., & Kim, K. (2026).** Operationally constrained zero-day intrusion
detection with target-FPR calibration and similarity graph construction.
*Applied Sciences, 16*(5), 2284.

- DOI: https://doi.org/10.3390/app16052284
- Halaman jurnal: https://www.mdpi.com/2076-3417/16/5/2284
- **PDF ✅: https://www.mdpi.com/2076-3417/16/5/2284/pdf**

Kenapa relevan: protokol pengujiannya hampir identik dengan sistem ini. Ambang
τ(α) dihitung sebagai kuantil (1 − α) dari skor trafik *benign* pada data
validasi, lalu dipakai tanpa perubahan pada data uji, dengan tiga target
α = 0,001, 0,01, dan 0,05 dilaporkan berdampingan. Alasan melaporkan lebih dari
satu α dijelaskan di Bagian 2.3: pada rezim ketat (target FPR sangat kecil),
perubahan kecil di ekor distribusi skor menimbulkan pelanggaran relatif yang
besar — jadi 5% mewakili rezim longgar dan 1% rezim ketat.

## 3. Anggaran FPR 1% dan 0,1%, serta bukti target bisa tidak tercapai

**Zhansaya, A., Konyrbayev, N., Dauitbayeva, A., Elmira, T., Almenova, A.,
Kazhymurat, G., Karim, N., & Cho, Y. I. (2026).** Threshold selection and attack
type generalization in XGBoost and denoising autoencoder intrusion detection.
*Information, 17*(11), 1155.

- DOI: https://doi.org/10.3390/info17111155
- Halaman jurnal: https://www.mdpi.com/2078-2489/17/11/1155
- **PDF ✅: https://www.mdpi.com/2078-2489/17/11/1155/pdf**

Kenapa relevan: memakai *anggaran* FPN benign 1% dan 0,1% yang dibagi ke dua
cabang model, dengan alasan operasional (target ketat berarti paling banyak satu
alarm palsu per 1.000 aliran benign kalibrasi). Penting untuk bagian pembahasan /
keterbatasan: pada target 1%, rata-rata FPR uji di holdout UNSW-NB15 justru
4,38% — target FPR mengikat data kalibrasi, bukan menjamin laju yang sama di
trafik evaluasi.

## 4. Perbandingan metode penentuan ambang untuk deteksi anomali jaringan

**Komadina, A., Martinić, M., Groš, S., & Mihajlović, Ž. (2024).** Comparing
threshold selection methods for network anomaly detection. *IEEE Access, 12*,
124943–124973.

- DOI: https://doi.org/10.1109/ACCESS.2024.3452168
- Lisensi: CC BY 4.0 (open access)
- Halaman jurnal: https://ieeexplore.ieee.org/document/10659855
- **PDF ⚠️: https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=10659855**
  (IEEE memblokir pengunduh otomatis; buka lewat browser, lalu "Download PDF")

Kenapa relevan: survei/perbandingan sistematis beberapa keluarga metode penentuan
ambang pada deteksi anomali jaringan, termasuk pendekatan persentil. Berguna
sebagai pembanding metodologis: menunjukkan bahwa penentuan ambang adalah
keputusan desain tersendiri, dan ambang berbasis persentil/FPR target adalah satu
dari beberapa pilihan yang dibandingkan. Dipakai di bab metodologi untuk
membenarkan pilihan "kuantil skor benign pada 1 − α".

## 5. Dasar formal: ambang = taraf signifikansi (conformal), dibandingkan pada α = 0,05 dan 0,01

**Bani Melhem, M., Barbón, A., Georgious, R., & Bayón, L. (2026).**
Geometry-conditioned conformal calibration for guaranteed false-alarm control in
uncertain nonlinear photovoltaic systems. *Applied Sciences, 16*(20), 10156.

- DOI: https://doi.org/10.3390/app162010156
- Halaman jurnal: https://www.mdpi.com/2076-3417/16/20/10156
- **PDF ✅: https://www.mdpi.com/2076-3417/16/20/10156/pdf**

Kenapa relevan: memberi rumus ambang yang eksplisit dan dapat disitasi —
q̂_α = skor kalibrasi terkecil ke-⌈(n+1)(1−α)⌉, dengan alarm bila skor melewati
ambang itu — serta membandingkan langsung α ∈ {0,05; 0,01}. Dilaporkan bahwa pada
α = 0,05 laju alarm palsu nyata terjaga di 5,4%–6,2%, yaitu bukti empiris bahwa
memilih α memang menetapkan FPR. Catatan: domainnya sistem fotovoltaik, bukan
jaringan, jadi pakai untuk **landasan statistik ambang**, bukan sebagai pembanding
hasil deteksi DDoS.

---

## Tambahan: kenapa FPR tinggi tidak bisa diterima secara operasional

**Hartman, T., Reeves, D., & Jones, A. (2023).** A controlled experiment on the
impact of intrusion detection false alarm rate on analyst performance.
*Proceedings of the Human Factors and Ergonomics Society Annual Meeting, 67*(1),
220–225.

- DOI: https://doi.org/10.1177/21695067231192573
- **PDF ⚠️ (repositori institusi, gratis):**
  https://repository.uncw.edu/server/api/core/bitstreams/1e6e647a-6785-4e9a-936b-a84479b71f7b/content
  (menolak pengunduh otomatis; buka lewat browser)

Kenapa relevan: bukti eksperimental bahwa laju alarm palsu yang tinggi menurunkan
kinerja analis — kelompok dengan laju alarm palsu 86% mengalami presisi 47% lebih
rendah dan waktu pengerjaan 40% lebih lambat dibanding kelompok 50%. Dipakai untuk
membenarkan kenapa evaluasi perlu menyertakan titik operasi ketat (1%), bukan
hanya 5%.

> **Catatan nama penulis:** daftar penulis entri tambahan ini saya ambil dari
> metadata pencarian, belum dicek baris demi baris di PDF-nya. Mohon cocokkan
> nama dan ejaannya saat memasukkan ke daftar pustaka.

---

## Landasan klasik (di luar 5 tahun, tetapi tetap standar disitasi)

Kalau pembimbing meminta akar teoretisnya, dua sumber ini yang biasa disitasi
oleh referensi 1–6 di atas:

- **Axelsson, S. (2000).** The base-rate fallacy and its implications for the
  difficulty of intrusion detection. *ACM TISSEC, 3*(3), 186–205.
  https://doi.org/10.1145/357830.357849 — PDF salinan kuliah:
  https://www.profsandhu.com/cs6393_s20/p186-axelsson.pdf
- **Sommer, R., & Paxson, V. (2010).** Outside the closed world: On using machine
  learning for network intrusion detection. *IEEE S&P 2010*, 305–316.
  https://doi.org/10.1109/SP.2010.25 — PDF penulis:
  https://www1.icsi.berkeley.edu/pubs/networking/outsidethe10.pdf

---

### Catatan verifikasi
- Metadata referensi 1, 2, 3, dan 5 dibaca langsung dari halaman penerbit MDPI.
- Metadata referensi 4 dan tambahan diambil dari Crossref (penulis, volume,
  halaman, tahun, lisensi).
- Empat link PDF MDPI sudah diuji dan merespons 200. Link IEEE dan repositori
  UNCW menolak pengunduh otomatis, tetapi dapat diunduh lewat browser.
- Referensi 1, 2, 3, dan 5 berasal dari jurnal MDPI (open access). Jika program
  studi membatasi sumber MDPI, referensi 4 (IEEE Access) dan tambahan (HFES)
  dapat dijadikan sitasi utama.

---

## Referensi khusus Isolation Forest & LOF

Daftar terpisah untuk jurnal yang memakai Isolation Forest / Local Outlier Factor
dengan ambang berbasis `contamination` atau persentil skor anomali ada di
[`referensi_fpr_isolationforest_lof.md`](referensi_fpr_isolationforest_lof.md).

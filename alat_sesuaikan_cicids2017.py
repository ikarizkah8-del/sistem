"""
Menyesuaikan nama kolom berkas CIC-IDS2017 (MachineLearningCVE) agar dapat dibaca sistem deteksi.

Contoh:
    python alat_sesuaikan_cicids2017.py "E:\\IKKKAAAA\\cicids2017\\MachineLearningCVE\\Wednesday-workingHours.pcap_ISCX.csv"

Yang dilakukan:
1. Nama kolom dirapikan: spasi di awal/akhir dibuang, "/s" -> "_Sec", "/" -> "_", spasi -> "_".
   Contoh: " Flow Bytes/s" -> "Flow_Bytes_Sec", " Down/Up Ratio" -> "Down_Up_Ratio".
2. Kolom "Fwd Header Length" yang muncul dua kali di CIC-IDS2017: salinan keduanya dibuang.
3. Hanya baris BENIGN dan serangan DoS/DDoS berbasis HTTP yang dipertahankan (sesuai ruang lingkup).
   Jenis lain (mis. Heartbleed) dibuang.
4. Hasil disimpan sebagai berkas baru di folder yang sama: <nama>_siap_uji.csv. Berkas asli tidak diubah.
"""
import os
import re
import sys

import pandas as pd

SERANGAN_HTTP = {"DoS Hulk", "DoS GoldenEye", "DoS slowloris", "DoS Slowhttptest", "DDoS"}


def nama_baru(c):
    c = c.strip()
    if re.search(r"\.\d+$", c):           # kolom kembar yang diberi akhiran .1 oleh pandas
        return None
    c = c.replace("/s", "_Sec").replace("/", "_")
    return re.sub(r"\s+", "_", c)


def main(src):
    df = pd.read_csv(src, low_memory=False, encoding="latin-1")
    peta = {c: nama_baru(c) for c in df.columns}
    df = df[[c for c, b in peta.items() if b]].rename(columns=peta)
    df["Label"] = df["Label"].astype(str).str.strip()
    awal = df["Label"].value_counts()
    df = df[(df["Label"] == "BENIGN") | df["Label"].isin(SERANGAN_HTTP)]
    out = os.path.splitext(src)[0] + "_siap_uji.csv"
    df.to_csv(out, index=False)
    print("Label pada berkas asli:\n" + awal.to_string())
    print(f"\nDisimpan: {out}\nBaris: {len(df):,} | Kolom: {df.shape[1]}")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])

# Struktur Direktori Handbook & FAQ per Cabang

Folder ini digunakan untuk menyimpan file PDF buku panduan (handbook) serta file FAQ untuk setiap cabang sekolah MHIS:

```
handbooks/
├── bintaro/                 # branch=1 (dc=1, preschool=2, primary=3, secondary=4)
│   ├── handbook_dc.pdf
│   ├── handbook_preschool.pdf
│   ├── handbook_primary.pdf
│   ├── handbook_secondary.pdf
│   └── faq_<divisi>.(pdf|md|txt|json)   # opsional, atau faq.(pdf|md|txt|json)
├── bangka/                  # branch=2 (preschool=5, primary=6, secondary=7)
│   ├── handbook_preschool.pdf
│   ├── handbook_primary.pdf
│   ├── handbook_secondary.pdf
│   └── faq_<divisi>.(pdf|md|txt|json)
└── semarang/                # branch=3 (primary=8)
    ├── handbook_primary.pdf
    └── faq_primary.(pdf|md|txt|json)
```

### Aturan & Mekanisme Fallback:
1. Setiap cabang (`bintaro`, `bangka`, `semarang`) dapat memiliki file PDF handbook dan file FAQ tersendiri untuk tiap divisi (`dc`, `preschool`, `primary`, `secondary`).
2. **Format FAQ yang Didukung**: `.pdf`, `.md`, `.txt`, atau `.json` dengan nama `faq_<divisi>.<ext>` (misalnya `faq_primary.pdf` atau `faq_primary.md`), serta opsional `faq.<ext>` untuk FAQ umum cabang. Jawaban dari FAQ dan Kalender Akademik mengembalikan `citations: []` (tanpa nomor halaman).
3. **Fallback Otomatis**: Jika file pada folder cabang belum diunggah atau belum tersedia, sistem akan otomatis mencari file default di folder root aplikasi (`handbook_<divisi>.pdf` atau `faq_<divisi>.<ext>`).
4. Sistem mendeteksi perubahan file secara otomatis (hot-reload per-file) tanpa perlu me-restart server.

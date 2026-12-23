![img.png](img.png)# Product Requirements Document (PRD)

## Digital Banking Review Analysis

| Atribut | Keterangan |
|---|---|
| Versi | 1.0 |
| Jenis proyek | AI / Natural Language Processing |
| Status | Implementasi final; verifikasi akses publik sebelum submission |
| Repository | [GitHub](https://github.com/AntoniusChandra/digital-banking-review-analysis) |
| Live dashboard | Lihat tautan Live Dashboard pada README repository |

## 1. Product overview

Digital Banking Review Analysis adalah aplikasi analisis ulasan pengguna myBCA, BRImo, dan Livin’ dari Google Play. Aplikasi menggunakan model klasifikasi sentimen berbasis teks untuk mengelompokkan ulasan menjadi negative, neutral, dan positive. Hasilnya disajikan dalam dashboard interaktif, dilengkapi perbandingan antar aplikasi, kategori keluhan berbasis kata kunci, dan prediksi untuk teks baru.

## 2. Problem statement

- Jumlah ulasan yang besar menyulitkan analisis manual.
- Rating bintang tidak selalu sesuai dengan isi ulasan. Pengguna dapat memberikan rating tinggi sambil menyampaikan keluhan.
- Perbedaan periode pengambilan ulasan dapat memengaruhi perbandingan antar aplikasi.
- Sentimen negatif saja belum menjelaskan masalah produk yang disebutkan dalam ulasan.

## 3. Objectives

1. Membangun model yang memprediksi sentimen dari isi ulasan, tanpa memerlukan rating sebagai input atau target utama.
2. Menampilkan distribusi sentimen dan tren ulasan.
3. Membandingkan ketiga aplikasi pada periode yang sama.
4. Mengidentifikasi kategori keluhan menggunakan aturan pencocokan kata kunci.
5. Menyediakan demonstrasi prediksi langsung melalui Streamlit.

## 4. Target users

| Pengguna | Kebutuhan |
|---|---|
| Product manager | Memahami sentimen dan area produk yang perlu diinvestigasi. |
| Customer experience analyst | Menelusuri kategori keluhan dan perubahan sentimen. |
| QA / engineering | Mengidentifikasi indikasi masalah login, transaksi, performa, dan kategori lainnya. |
| Reviewer proyek AI | Mengevaluasi metodologi, performa model, serta demonstrasi aplikasi. |

Dashboard merupakan alat analisis eksploratif, bukan sistem monitoring internal bank atau penentu kualitas bank secara menyeluruh.

## 5. Scope

### In scope

- 15.000 ulasan: 5.000 ulasan dari masing-masing aplikasi.
- Preprocessing, pemeriksaan duplikasi, dan pemeriksaan overlap data evaluasi.
- Content-based labeling menggunakan RoBERTa dan label manual pada teks tertentu.
- TF-IDF unigram dan bigram serta Multinomial Naive Bayes.
- Eksperimen prior kelas, sample weighting, dan tuning parameter alpha.
- Evaluasi menggunakan validation set dan 300 ulasan audit yang telah ditinjau manusia.
- Dashboard ringkasan sentimen, perbandingan aplikasi, analisis keluhan, dan prediksi teks.
- Penyimpanan pipeline model, metadata, laporan, serta publikasi aplikasi.

### Out of scope

- Scraping otomatis terjadwal atau monitoring real-time.
- Fine-tuning RoBERTa atau IndoBERT.
- Topic modeling unsupervised (LDA, NMF, BERTopic).
- Klasifikasi topik menggunakan model ML terpisah.
- Analisis aspek sentimen pada setiap fitur dalam satu ulasan.
- Integrasi dengan sistem internal bank, pengelolaan akun, maupun transaksi pengguna.

## 6. Functional requirements

| ID | Fitur | Acceptance criteria |
|---|---|---|
| FR-01 | Overview | Menampilkan jumlah ulasan dan persentase sentimen berdasarkan filter aplikasi dan periode. |
| FR-02 | Filter aplikasi | Pengguna dapat memilih aplikasi yang dianalisis; ringkasan mengikuti pilihan. |
| FR-03 | Filter periode | Pengguna dapat memilih semua ulasan atau common period untuk membandingkan periode yang setara. |
| FR-04 | Visualisasi | Distribusi sentimen, perbandingan aplikasi, dan tren yang disajikan menggunakan data prediksi yang tersedia. |
| FR-05 | Complaint analysis | Menampilkan frekuensi kategori keluhan berdasarkan pencocokan kata kunci. Satu ulasan dapat cocok dengan beberapa kategori. |
| FR-06 | Sentiment prediction | Pengguna dapat memasukkan ulasan berbahasa Indonesia tanpa menyertakan rating, lalu memperoleh salah satu dari tiga kelas sentimen. |
| FR-07 | Prediction details | Menampilkan confidence prediksi, probabilitas kelas, dan jumlah fitur yang dikenali. |
| FR-08 | Unknown text warning | Jika tidak ada fitur yang dikenali, aplikasi menampilkan peringatan bahwa prediksi tidak andal. |
| FR-09 | Model reuse | Aplikasi memuat pipeline yang sudah dilatih tanpa mewajibkan pengguna menjalankan ulang training. |

## 7. Data and AI methodology

### 7.1 Data collection and splitting

| Dataset | Jumlah | Peran |
|---|---:|---|
| Analytics | 15.000 | Analisis dashboard, dengan frekuensi ulasan tetap dipertahankan |
| Modeling | 11.736 | Teks unik hasil persiapan data untuk pelatihan dan validasi |
| Training | 9.388 | Melatih TF-IDF dan classifier |
| Validation | 2.348 | Membandingkan eksperimen model |
| Human-reviewed audit | 300 | Evaluasi terhadap label yang telah ditinjau manusia dengan bantuan AI |

Audit awal dipilih dari rating-based strata. Label akhir audit mengikuti isi teks, sehingga distribusi kelas akhir tidak seimbang. Teks audit dikeluarkan dari data pelatihan dan validasi, termasuk pemeriksaan overlap setelah preprocessing.

### 7.2 Content-based labeling

Audit awal menunjukkan kesesuaian label rating terhadap referensi audit sebesar 58,00%, sedangkan prediksi pretrained Indonesian RoBERTa sebesar 80,33%. Oleh karena itu, setelah diskusi mentor, proyek akhir menggunakan label berbasis konten, bukan hybrid rule berbasis rating.

- 11.689 teks modeling memperoleh pseudo-label dari pretrained RoBERTa (`w11wo/indonesian-roberta-base-sentiment-classifier`).
- 47 teks memperoleh label manual yang dipertahankan dari tahap koreksi sebelumnya.
- Distribusi label modeling: 8.009 negative, 1.121 neutral, 2.606 positive.

RoBERTa berfungsi sebagai pemberi pseudo-label; model yang dilatih dan digunakan aplikasi adalah Multinomial Naive Bayes.

### 7.3 Feature extraction and classifier

Pipeline inference:

```text
Review text
    -> Text preprocessing
    -> TF-IDF vectorizer
    -> Multinomial Naive Bayes
    -> Predicted sentiment and class probabilities
```

TF-IDF menggunakan unigram dan bigram dengan vocabulary final 18.045 fitur (4.097 unigram dan 13.948 bigram). Vectorizer dipelajari dari training set. Validation dan audit hanya ditransformasi dengan vocabulary yang telah dipelajari. Preprocessing saat inference mengikuti prosedur training.

Class imbalance ditangani menggunakan balanced sample weights. Parameter smoothing alpha dipilih melalui cross-validation berdasarkan Macro F1. Konfigurasi terpilih: alpha = 5, fit_prior = True, balanced sample weighting saat training.

### 7.4 Complaint categories

Pencocokan kata kunci / regular expression pada ulasan yang diprediksi negative:

- Login & Account Access
- App Error & Crash
- Update
- Verification & OTP
- Transaction
- Performance & Connection
- Balance & Fees
- Customer Service

Kategori bersifat multi-label dan berbasis aturan; bukan prediksi model sentimen atau hasil topic modeling. Ulasan yang tidak cocok tetap tidak terpetakan, bukan dipaksa masuk kategori.

## 8. Non-functional requirements

| ID | Requirement |
|---|---|
| NFR-01 | Reproducibility: dependency aplikasi dicatat melalui pyproject.toml dan uv.lock. |
| NFR-02 | Usability: dashboard menyediakan tiga halaman yang mudah dinavigasi. |
| NFR-03 | Efficiency: pemuatan data dan model dapat di-cache; inference tidak memerlukan GPU atau retraining. |
| NFR-04 | Maintainability: preprocessing dan inference dipisahkan ke modul Python; notebook eksperimen disimpan terpisah dari UI. |
| NFR-05 | Privacy: distribusi publik menggunakan data dashboard tanpa kolom teks ulasan mentah, review ID, dan balasan pengembang. Audit notebook dan artefak lain tetap diperlukan sebelum publikasi. |
| NFR-06 | Transparency: hasil ditampilkan sebagai estimasi model, dengan peringatan pada input tanpa fitur yang dikenali. Probability model bukan jaminan bahwa prediksi benar. |

## 9. Evaluation and success criteria

Kriteria evaluasi di bawah ini merupakan kriteria penerimaan yang digunakan untuk dokumentasi final, bukan target numerik yang diklaim telah ditetapkan sebelum eksperimen.

### 9.1 Model performance

Macro F1 menjadi metrik utama untuk memperhatikan semua kelas sentimen, termasuk kelas minoritas.

| Eksperimen | Validation accuracy | Validation Macro F1 |
|---|---:|---:|
| Baseline | 83,52% | 56,55% |
| Uniform prior | 85,60% | 62,12% |
| Balanced sample weight | 84,37% | 70,73% |
| Balanced + tuning alpha | 85,09% | 71,34% |

Best cross-validation Macro F1: 71,54%.

| Dataset | Accuracy | Macro F1 |
|---|---:|---:|
| Training | 89,84% | 83,46% |
| Validation | 85,09% | 71,34% |
| Human-reviewed audit | 85,00% | 66,50% |

Audit: 255 prediksi benar dari 300 ulasan. F1 negative = 91,65%; neutral = 21,28%; positive = 86,57%.

### 9.2 Implementation verification

| Check | Hasil berdasarkan pengujian proyek |
|---|---|
| Validation checks untuk preprocessing | Tidak ada teks kosong, duplikat, atau overlap evaluasi |
| Verifikasi model Colab vs Mac | 10/10 label cocok; probabilitas cocok dalam toleransi numerik |
| Inference seluruh dataset analisis | 15.000 prediksi; 8/8 pemeriksaan inference lulus |
| Streamlit lokal dan deployment | Telah dijalankan; akses publik perlu diverifikasi sebelum submission |
| Keamanan artefak publik | Kolom data dashboard diperiksa; pemindaian vocabulary dan keyword tidak menemukan email atau urutan angka panjang. Pemeriksaan ini bukan jaminan bebas seluruh informasi sensitif. |

## 10. Dashboard findings

Prediksi pada 15.000 ulasan:

| Sentimen | Jumlah | Persentase |
|---|---:|---:|
| Negative | 8.339 | 55,59% |
| Neutral | 1.406 | 9,37% |
| Positive | 5.255 | 35,03% |

Common period: 20 November sampai 17 Desember 2026, 7.947 ulasan.

| Aplikasi | Jumlah ulasan | Persentase negative |
|---|---:|---:|
| BRImo | 4.984 | 57,00% |
| Livin’ | 2.274 | 64,91% |
| myBCA | 689 | 51,23% |

Periode yang sama mengurangi perbedaan cakupan waktu, tetapi ukuran sampel masih berbeda. Angka adalah distribusi prediksi model pada sampel, bukan estimasi seluruh nasabah.

Kategori complaint yang paling banyak disebutkan pada seluruh ulasan yang diprediksi negative adalah login & akses akun (16,58%), update (15,99%), dan transaksi (14,38%). Sebanyak 5.515 dari 8.339 ulasan cocok dengan minimal satu kategori (66,14% coverage). Coverage bukan akurasi klasifikasi kategori; validitas kategorisasi belum diukur dengan label kategori manual.

## 11. Technical architecture and deliverables

- Data collection: Python, google-play-scraper.
- Data processing: pandas, NumPy.
- Pseudo-labeling: pretrained RoBERTa, Hugging Face Transformers, PyTorch (Colab).
- Modeling: scikit-learn (TF-IDF, MultinomialNB).
- Serialization: joblib.
- Web application: Streamlit dan Plotly.
- Local dependency management: uv.
- Version control: Git/GitHub.

| Artefak | Lokasi repository |
|---|---|
| Streamlit entry point | `app/main.py` |
| Halaman aplikasi | `app/pages/` |
| Pipeline siap pakai | `models/sentiment_content_nb_pipeline.joblib` |
| Metadata | `models/sentiment_content_nb_metadata.json` |
| Dashboard data | `data/processed/dashboard_dataset.csv` |
| Notebook eksperimen | `notebooks/` |
| Laporan hasil | `reports/` |
| Modul preprocessing dan inference | `src/digital_banking_review_analysis/` |

Menjalankan aplikasi dari root repository:

```bash
uv sync
uv run streamlit run app/main.py
```

Training ulang tidak diperlukan untuk menjalankan dashboard. Notebook training memerlukan data pendukung yang tidak seluruhnya didistribusikan di repository publik. Model joblib sebaiknya hanya dimuat dari sumber tepercaya.

## 12. Limitations and future improvements

- Pseudo-label RoBERTa dapat mewariskan kesalahan kepada model Naive Bayes.
- Kelas neutral masih sulit dikenali (F1 21,28%; hanya 5 dari 23 ulasan neutral audit terklasifikasi benar).
- Audit 300 ulasan tidak digunakan untuk fitting model final, tetapi digunakan pada eksplorasi strategi labeling sebelumnya dan ditinjau dengan bantuan AI. Karena itu, hasilnya bukan pengujian independen yang sepenuhnya baru.
- TF-IDF dapat gagal mengenali typo, slang, emoji, kata langka, dan ironi. Empat ulasan audit menjadi zero vectors.
- Sebagian data dashboard juga merupakan data yang sebelumnya digunakan dalam modeling, sehingga hasil dashboard bersifat deskriptif, bukan evaluasi out-of-sample.
- Pencocokan kata kunci belum memahami konteks negasi atau memastikan penyebab sebenarnya dari keluhan.
- Data merupakan snapshot ulasan Google Play, bukan sampel acak seluruh pengguna perbankan.

Prioritas pengembangan selanjutnya: memperjelas pedoman anotasi kelas neutral, menambah label manusia dan audit baru yang independen, menguji character n-grams atau normalisasi typo, serta memvalidasi kategori keluhan dengan anotasi manual.

# FastAPI OCR — KTP / SIM / KTM

Layanan FastAPI tanpa database untuk `POST /v1/ocr/extract`. Inferensi memakai
bobot YOLO lokal per jenis dokumen dan **satu pembaca teks PP-OCRv6 per worker**. Semua proses gambar dan OCR berlangsung lokal; gambar tidak dikirim
ke penyedia model.

## Arsitektur MVC untuk API JSON

```text
src/
  main.py                 # app factory, lifespan, health, metadata request
  auth.py                 # X-Service-Key, constant-time comparison
  config.py               # konfigurasi aplikasi dan secret
  models.py               # model Pydantic dasar
  exceptions.py           # handler error seragam tanpa data dokumen
  ocr/
    router.py             # pemetaan URL
    controller.py         # controller HTTP / dependency injection
    schemas.py            # model kontrak request/response
    views.py              # presentasi respons JSON, bukan template HTML
    service.py            # orkestrasi kualitas, limiter, engine, adapter
    dependencies.py       # decode gambar dan validasi dimensi
    upload.py             # multipart terbatas, di memori
    limiter.py            # satu inferensi per worker, tanpa antrean
    quality.py            # Laplacian dan intensitas
    normalizers.py        # NIK, tanggal, gender, status perkawinan
    constants.py
    config.py
    exceptions.py
  engines/
    registry.py           # pemuatan, readiness, lifecycle
    paddle.py             # shared TextRecognition PP-OCRv6_medium_rec
    yolo.py                # deteksi kartu dan ROI field kontrak
    preprocessing.py
    adapters.py           # alias label YOLO dan utilitas adapter
    base.py
    config.py
    ktp/{pipeline,adapter}.py
    sim/{pipeline,adapter}.py
    ktm/{pipeline,adapter}.py
```

Bobot YOLO yang digunakan, **bukan bagian dari Git**:

- `model/ktp/weights/best.pt` — bukan `last.pt`.
- `model/sim/best_sim_yolo26n.pt`.
- `model/ktm/best_ktm_yolo26n.pt`.

Ketiga notebook melatih YOLO untuk lokasi field. PaddleOCR adalah pembaca teks
pretrained. Sesuai keputusan konfigurasi bersama, seluruh engine memakai satu
`TextRecognition(model_name="PP-OCRv6_medium_rec")`, jalur utama notebook KTP
(model yang sama dengan yang dipilih `PaddleOCR(lang="id")`). Mode ini hanya
mengenali teks: YOLO sudah menentukan lokasi field, sehingga deteksi teks tidak
perlu diulang. Pada sampel KTM 16 MP, waktunya turun dari sekitar 58 detik
(pipeline lengkap) menjadi sekitar 4 detik. Konsekuensinya satu ROI dianggap satu
baris teks; ROI yang membungkus dua baris (misalnya nama panjang pada SIM) belum
diuji dan dapat terbaca kurang baik. SIM pada notebook memakai PaddleOCR penuh
(PP-OCRv5), KTM memakai PP-OCRv4 bahasa Inggris; hasilnya dapat berbeda.

Versi paket `paddleocr==3.7.0` berbeda dari versi model `PP-OCRv6`.
Bobot deteksi/pengenal teks Paddle diunduh saat persiapan awal dan dicache oleh
PaddleX, umumnya pada `~/.paddlex/official_models/`. Download awal memerlukan
internet ke penyedia model dan harus diselesaikan sebelum deployment offline.
Foto pengujian tidak diperlukan untuk download atau warm-up (warm-up sintetis).

## Setup: jalankan dari root proyek

Python 3.12. Gunakan `.venv` untuk Python dan paket saja. Repository Git berada
di root `fast-api/`, bukan di `.venv/`.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements/prod.txt -r requirements/dev.txt
Copy-Item .env.example .env
```

Isi `OCR_SERVICE_KEY` pada `.env` dengan kunci acak yang kuat; jangan gunakan
kunci contoh dan jangan commit `.env`. Contoh pembuatan kunci:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Setelah konfigurasi siap:

```powershell
$env:OMP_NUM_THREADS = "2"
python -m uvicorn src.main:app --host 127.0.0.1 --port 8001 --workers 1
```

Jika tidak mengaktifkan environment, gunakan interpreter
`.\.venv\Scripts\python.exe` sebagai pengganti `python`.

### Linux / shell POSIX

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements/prod.txt -r requirements/dev.txt
cp .env.example .env
# Isi OCR_SERVICE_KEY sebelum menjalankan layanan.
OMP_NUM_THREADS=2 python -m uvicorn src.main:app --host 127.0.0.1 --port 8001 --workers 1
```

`ENVIRONMENT=local` atau `staging` mengaktifkan `/docs` dan `/openapi.json`.
Production mematikan keduanya. Kunci kosong membuat startup gagal.
Recognizer default adalah `PP-OCRv6_medium_rec`. Untuk eksperimen lokal/staging,
model dapat diganti tanpa mengubah kode dengan `PADDLE_REC_MODEL`; pastikan nama
model tersedia pada versi PaddleOCR yang terpasang. Model yang tidak didukung akan
membuat startup gagal secara aman.
`GET /health` mengembalikan status engine; readiness terganggu menghasilkan 503.
Pemuatan tiga YOLO dan Paddle hanya satu kali per worker, dengan warm-up.
Pada Windows, Torch sengaja diimpor sebelum Paddle untuk mencegah konflik DLL.

## Kontrak API

Permintaan multipart:

- Header wajib: `X-Service-Key`.
- Header opsional: `X-Request-Id`, 1–128 karakter aman; nilai tidak valid diganti UUID.
- `document_type`: `KTP`, `SIM`, atau `KTM` (case-sensitive).
- `file`: gambar yang benar-benar dapat didecode; `Content-Type` tidak dipercaya.

Respons sukses: `status`, `request_id`, `document_type`, `quality`, `fields`,
`missing_fields`, `processing_ms`. Setiap field memiliki `value` dan `confidence`.

| Jenis | Field kontrak |
|---|---|
| KTP | nik, nama_lengkap, tempat_lahir, tanggal_lahir, jenis_kelamin, golongan_darah, alamat, rt_rw, kelurahan_desa, kecamatan, agama, status_perkawinan, pekerjaan, kewarganegaraan, berlaku_hingga, kota_kabupaten, provinsi, nomor_dokumen |
| SIM | nama_lengkap, tempat_lahir, tanggal_lahir, golongan_darah, jenis_kelamin, alamat, pekerjaan, masa_berlaku, diterbitkan_oleh, golongan_sim, nomor_dokumen |
| KTM | nama_lengkap, kampus, jurusan, masa_berlaku, nomor_dokumen |

**Kontrak ini sudah direvisi** dari TDD §6.3: semua field yang dibaca model dikirim
karena Sistem Pendataan RT menyimpannya. Amandemen §6.3 dan pemetaan Laravel perlu
dicatat di dokumen spesifikasi; berkas TDD tidak diubah dari repository ini.

`nomor_dokumen` adalah NIK/nomor SIM/NIM. Jika nomor tidak terbaca, field **tidak
dipalsukan**: dihilangkan dari `fields` dan dicatat di `missing_fields`, seperti
field lain. NIK hanya dikembalikan untuk KTP dan sama dengan nomor dokumennya.
NIK dengan jumlah digit selain 16 dihilangkan; digit yang hilang tidak ditebak.
NIM alfanumerik dipertahankan. Nomor KK dan field di luar tabel tidak pernah
dikembalikan. Karena kini memuat alamat, agama, dan data pribadi lain, respons
dan log harus diperlakukan sebagai data pribadi (log layanan tetap tanpa nilai).

Format nilai (usulan, selaraskan dengan Laravel): `jenis_kelamin` Laki-laki /
Perempuan; `agama` Islam, Kristen, Katolik, Hindu, Buddha, Konghucu;
`golongan_darah` A/B/AB/O; `kewarganegaraan` WNI/WNA; `rt_rw` `001/002`;
`tanggal_lahir` dan `masa_berlaku` SIM berformat `YYYY-MM-DD`; `berlaku_hingga` KTP
tanggal ISO atau `SEUMUR HIDUP`; `masa_berlaku` KTM `MM/YY`; `golongan_sim` A, B I,
B II UMUM, dll.; `provinsi` tanpa kata "PROVINSI". Nilai enumerasi yang tidak dapat
dicocokkan dihilangkan (masuk `missing_fields`), bukan ditebak. Teks bebas
(alamat, pekerjaan, nama wilayah, jurusan) hanya dirapikan menjadi huruf besar;
pencocokan fuzzy ke daftar referensi seperti di notebook belum diport.

Gambar harus memiliki sisi panjang >= 800 dan sisi pendek >= 500 piksel (aturan
TDD). Untuk uji lokal dengan gambar lebih kecil, turunkan lewat environment
(`MIN_LONG_SIDE`, `MIN_SHORT_SIDE`) tanpa mengubah kode; nilai bawaan tetap TDD.
Default batas file 5.500.000 byte dan resolusi maksimum 20 juta piksel.
Multipart dibatasi saat streaming dan tidak boleh rollover ke disk.

Kualitas gagal menghasilkan HTTP 200 `quality_failed`, `fields={}`, dengan alasan
`blur`, `too_dark`, atau `too_bright`. Ketajaman diukur (variansi Laplacian) pada
gambar yang dinormalkan ke sisi panjang 1000 piksel, karena nilai pada resolusi
asli turun drastis untuk foto kamera 12-16 MP dan menandai foto tajam sebagai
`blur`. Ambang awal Laplacian disetel ke 25 agar tidak terlalu ketat untuk kartu
yang sedikit lembut; nilai ini **belum dikalibrasi pada foto lapangan**. Ubah lewat `BLUR_MIN_LAPLACIAN_VAR`,
`DARK_MAX_MEAN`, `BRIGHT_MIN_MEAN` bila perlu. Tidak ada retry internal.

| HTTP | Kode |
|---|---|
| 401 | unauthorized |
| 413 | file_too_large |
| 415 | unsupported_media |
| 422 | invalid_request |
| 503 | service_busy, dengan Retry-After |
| 504 | ocr_timeout |
| 500 | internal_error |

Satu OCR per worker, tanpa antrean. Respons 504 diberikan setelah 60 detik, tetapi
thread CPU tidak dapat dihentikan paksa. Worker tetap sibuk sampai inferensi lama
benar-benar selesai. Shutdown menunggu thread sebelum melepas model.

## Pengujian dan privasi

```sh
python -m pytest -q
python -m ruff check src tests scripts
python -m ruff format --check src tests scripts
```

Unit/API tests memakai data sintetis dan engine palsu, tanpa model atau foto
pribadi. Smoke test asli bersifat opt-in:

```sh
python -m scripts.smoke_test
python -m scripts.smoke_test --engine-only
```

Letakkan sampel privat **hanya secara lokal** di:

```text
tests/test-images/ktp.jpg
tests/test-images/sim_example.jpg
tests/test-images/ktm.jpg
```

Seluruh direktori diabaikan Git, termasuk format lain selain JPG. `model/`,
`ipynb/`, `.venv/`, dan `.env` juga diabaikan. Notebook tidak di-commit karena
output sel bisa memuat gambar atau teks identitas. Jangan menggunakan
`git add -f` untuk direktori ini.

Smoke test mematikan output Python/native backend, tidak mencetak respons OCR,
dan hanya menampilkan metadata. Tidak ada gambar, crop, atau hasil OCR yang
disimpan. `--engine-only` menguji inferensi secara serial tanpa kebijakan HTTP
ukuran/kualitas/timeout agar keterbatasan model dapat dibedakan dari penolakan API;
mode ini **tidak mengubah konfigurasi layanan**, dan melaporkan apakah durasinya
melewati anggaran API. Exit code 1 berarti ada sampel gagal/tidak lengkap, bukan
alasan untuk menurunkan validasi produksi.

### Hasil smoke lokal awal (bukan pengukuran akurasi)

Endpoint asli (SIM dijalankan dengan `MIN_LONG_SIDE=600 MIN_SHORT_SIDE=400`
karena sampelnya 647x425):

| Sampel | Hasil |
|---|---|
| KTP | 200 ok, 18 dari 18 field kontrak, sekitar 16 detik (sekitar 1 detik per ROI) |
| SIM | 200 ok, **1 field** (alamat): pada sampel ini YOLO hanya menemukan alamat dan kartu |
| KTM | 200 ok, 5 dari 5 field, sekitar 6 detik (sebelumnya `quality_failed` blur dan 58 detik) |

Pada sampel SIM, detektor kartu memotong sebagian kartu (rasio kotak 2,1 padahal
kartu SIM sekitar 1,6) sehingga sebagian besar field hilang, dengan logika yang
sama seperti notebook. Pengujian harus diulang dengan foto SIM nyata beresolusi
memadai. Bacaan `kampus` KTM pada sampel ini juga tidak akurat (teks pada logo).

Ketiga model berhasil dimuat. Deployment Compose saat ini memakai satu worker.
Startup cache hangat sekitar 37–50 detik dan RSS satu worker setelah load sekitar
775–844 MiB pada mesin pengujian. Ini **bukan peak RAM** saat inferensi. Angka
bergantung perangkat.
Tidak ada ground truth teranotasi yang dibandingkan, sehingga kelengkapan field
bukan bukti kebenaran isinya.

**Belum siap dinyatakan lulus rilis:** perlu foto SIM nyata, kalibrasi ambang
kualitas dari banyak sampel (KTM uji berada tipis di atas ambang blur dan
rerata terang), dan evaluasi akurasi per field dengan ground truth. Jangan
menurunkan ambang kualitas semata agar smoke test lulus.


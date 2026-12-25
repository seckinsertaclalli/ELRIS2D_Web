# Katkı Rehberi

## Geliştirme Ortamı

```bash
git clone https://github.com/irfanakca/ELRIS2D_Web.git
cd ELRIS2D_Web
pip install -e ".[test]"
pytest -q                    # tüm testler geçmeli
```

Gerekenler: Python ≥ 3.10, numpy, scipy, flask, pytest.

## Proje Yapısı

```
elris2d_web/
├── core/
│   ├── datfile.py       — .DAT veri dosyası okuyucu
│   ├── fwd.py           — FEM ileri çözüm (düz çözüm) + Jacobian
│   ├── inversion.py     — Gauss-Newton ters çözüm
│   ├── cells.py         — Voronoi / üçgen hücreler
│   ├── fastlapack.py    — Bantlı Cholesky (OpenBLAS ctypes)
│   └── ml.py            — ML destekli akıllı ölçüm
├── web/
│   ├── index.html       — tarayıcı arayüzü
│   ├── app.js           — istemci mantığı
│   ├── style.css        — stiller
│   └── colormaps.js     — renk paletleri
├── server.py            — Flask API sunucusu
└── __init__.py          — sürüm numarası
```

## Katkı Türleri

### 1. Yeni Özellik

Yeni bir özellik eklerken:

1. `core/` altına modül ekle (veya mevcut modülü genişlet)
2. `tests/` altına test yaz
3. Gerekirse `server.py`'ye API endpoint'i ekle
4. README.md'yi güncelle
5. Commit mesajı: `ozellik: kısa açıklama`

Örnek: ML modülü eklendiğinde:
- `core/ml.py` — saf NumPy, ek bağımlılık yok
- `tests/test_ml.py` — 8 test
- `server.py` — `/api/ml/tahmin` ve `/api/ml/egit` endpoint'leri

### 2. Hata Düzeltme

1. Hatayı test ile yeniden üret
2. Düzelt
3. Testin geçtiğini doğrula
4. Commit mesajı: `düzeltme: kısa açıklama`

### 3. Performans İyileştirmesi

1. Önce mevcut performansı ölç (`pytest --durations=0`)
2. İyileştir
3. Testlerin hâlâ geçtiğini doğrula
4. Commit mesajı: `performans: kısa açıklama`

### 4. Dökümantasyon

Commit mesajı: `docs: kısa açıklama`

## Commit Kuralları

```
<tip>: <açıklama>

# tipler:
#   ozellik   — yeni fonksiyon
#   duzeltme  — hata düzeltme
#   performans — hız optimizasyonu
#   docs      — dökümantasyon
#   test      — test ekleme/güncelleme
#   refactor  — kod düzenleme (davranış değişmez)
```

## Test

```bash
pytest -q                    # tüm testler
pytest tests/test_core.py    # sadece çekirdek
pytest tests/test_ml.py -v   # ML testleri (ayrıntılı)
pytest -k "inversion"        # ters çözüm testleri
```

Testler veri dosyası gerektirmez; sentetik veriler kullanılır.

## Kod Stili

- Python 3.10+ (type hint uyumlu)
- Turkish variable names are acceptable (matching existing codebase)
- Docstrings in Turkish
- No external ML dependencies (NumPy only)
- Line length: ~100 chars (flexible)

## Fork ve Pull Request

1. Fork'la
2. `git checkout -b ozellik/benim-ozellik`
3. Değişiklikleri yap, testleri çalıştır
4. `git push origin ozellik/benim-ozellik`
5. GitHub'da Pull Request aç

## İletişim

- Issues: https://github.com/irfanakca/ELRIS2D_Web/issues
- Ana geliştirici: [irfanakca](https://github.com/irfanakca)
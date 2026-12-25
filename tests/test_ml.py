"""ML modülü testleri.

    pytest tests/test_ml.py -v
"""
import numpy as np
import pytest

from elris2d_web.core.ml import TahminAgı, MLOptions, AkilliOlcum, akilli_olcum_survey


class TestTahminAgı:
    """TahminAgı sınıfı testleri."""

    def test_hazirla(self):
        veri = np.sin(np.linspace(0, 4 * np.pi, 100)).astype(np.float32)
        ml = TahminAgı(pencere=10)
        X, y = ml.hazirla(veri)
        assert X is not None
        assert X.shape == (90, 10)
        assert y.shape == (90, 1)

    def test_hazirla_kisa_veri(self):
        veri = np.array([1.0, 2.0], dtype=np.float32)
        ml = TahminAgı(pencere=10)
        X, y = ml.hazirla(veri)
        assert X is None

    def test_egit_tahmin(self):
        np.random.seed(42)
        veri = np.sin(np.linspace(0, 4 * np.pi, 200)).astype(np.float32)
        ml = TahminAgı(pencere=10)
        ml.egit(veri, MLOptions(epoch=100, lr=0.005))
        tahmin = ml.tahmin(veri[-10:])
        # basit sinyal, makul bir tahmin olmalı
        assert abs(tahmin - veri[-1]) < 0.5

    def test_parametre_sayisi(self):
        ml = TahminAgı(pencere=10, gizli=[32, 16])
        tp = ml.parametre_sayisi
        # 10*32 + 32 + 32*16 + 16 + 16*1 + 1 = 320+32+512+16+16+1 = 897
        assert tp == 897

    def test_tahmin_boyut(self):
        ml = TahminAgı(pencere=5)
        veri = np.random.randn(50).astype(np.float32)
        ml.egit(veri, MLOptions(epoch=10))
        # farklı uzunlukta girdi
        girdi = veri[-5:]
        sonuc = ml.tahmin(girdi)
        assert isinstance(sonuc, float)


class TestAkilliOlcum:
    """AkilliOlcum sınıfı testleri."""

    def test_dongu(self):
        np.random.seed(42)
        # basit aritmetik dizi
        veri = np.arange(100, dtype=np.float32) * 0.01 + 100.0

        def olcum_fonk(i):
            return veri[i]

        opts = MLOptions(pencere=10, epoch=50)
        olcum = AkilliOlcum(olcum_fonk, 100, opts)
        sonuc = olcum.calistir()

        assert len(sonuc.sonuclar) == 100
        assert sonuc.mae >= 0

    def test_dongu_kisa(self):
        veri = np.array([1.0, 2.0, 3.0], dtype=np.float32)

        def olcum_fonk(i):
            return veri[i]

        opts = MLOptions(pencere=2, epoch=10)
        olcum = AkilliOlcum(olcum_fonk, 3, opts)
        sonuc = olcum.calistir()
        assert len(sonuc.sonuclar) == 3


class TestAkilliOlcumSurvey:
    """FEM entegrasyonlu akıllı ölçüm testleri."""

    @pytest.fixture
    def survey(self):
        from elris2d_web.core.datfile import read_dat
        import os
        yol = os.path.join(os.path.dirname(__file__), "..", "samples", "03_ISPARTA_0003.dat")
        return read_dat(yol)

    def test_akilli_olcum(self, survey):
        from elris2d_web.core.fwd import Forward, make_model
        model = make_model(survey)
        fwd = Forward(survey, model)
        fwd.calibrate()

        opts = MLOptions(pencere=15, epoch=50)
        sonuc = akilli_olcum_survey(survey, fwd, opts)

        assert len(sonuc.sonuclar) == survey.n
        assert sonuc.mae >= 0
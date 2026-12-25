"""ML destekli akıllı ERT ölçüm modülü.

FEM ileri çözümünü (düz çözüm) ve Gauss-Newton ters çözümünü kullanarak:
  1. Ölçüm öncesi ML ile sonraki değeri tahmin eder
  2. Tahmin ile gerçek ölçümü karşılaştırır
  3. Sapma büyükse tekrar ölçüm veya uyarı üretir
  4. Online öğrenme ile modeli günceller

Saf NumPy ile çalışır; GPU veya ek bağımlılık gerektirmez.

Kullanım:
    from elris2d_web.core.ml import TahminAgı, AkilliOlcum, MLOptions

    # mevcut bir Survey nesnesi ile
    ml = TahminAgı(pencere=15)
    ml.egit(veri)
    tahmin = ml.tahmin(son_n_veri)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np


# ═══════════════════════════════════════════════════════════════════
#  ML Seçenekleri
# ═══════════════════════════════════════════════════════════════════

@dataclass
class MLOptions:
    """ML ayarları."""
    pencere: int = 15          # kayan pencere boyutu
    gizli: list[int] = field(default_factory=lambda: [32, 16])  # gizli katmanlar
    epoch: int = 300          # eğitim epoch sayısı
    lr: float = 0.005         # öğrenme oranı
    esik: float = 0.08        # sapma eşiği (log10 biriminde)
    maks_tekrar: int = 3      # azami tekrar denemesi
    online: bool = True      # online güncelleme


# ═══════════════════════════════════════════════════════════════════
#  Tahmin Ağı (Kayan Pencere MLP)
# ═══════════════════════════════════════════════════════════════════

class TahminAgı:
    """ERT verisi tahmin ağı: son K ölçüme göre bir sonrakini tahmin eder.

    Mimari: [pencere → gizli[0] → gizli[1] → ... → 1]
    Kayan pencere ile zaman serisi tahmini yapar.

    Parametreler:
        veri: 1B NumPy dizisi (log10 rho_a veya ham rho_a)
        pencere: kaç önceki ölçüm kullanılacak
    """

    def __init__(self, pencere: int = 15, gizli: list[int] | None = None):
        self.pencere = pencere
        if gizli is None:
            gizli = [32, 16]
        self.gizli = gizli
        self._init_weights()
        self.orta_x = None
        self.std_x = None
        self.orta_y = None
        self.std_y = None

    def _init_weights(self):
        """Ağırlıkları başlat."""
        self.katmanlar = []
        onceki = self.pencere
        for h in self.gizli:
            self.katmanlar.append({
                "W": (np.random.randn(onceki, h) * math.sqrt(2.0 / onceki)).astype(np.float32),
                "b": np.zeros(h, dtype=np.float32),
            })
            onceki = h
        self.katmanlar.append({
            "W": (np.random.randn(onceki, 1) * math.sqrt(2.0 / onceki)).astype(np.float32),
            "b": np.zeros(1, dtype=np.float32),
        })

    def hazirla(self, veri: np.ndarray):
        """Kayan pencere ile eğitim çiftleri oluştur.

        Args:
            veri: 1B dizi (ham veya log10)

        Returns:
            X: (n-pencere, pencere) girişler
            y: (n-pencere, 1) çıkışlar
        """
        n = len(veri)
        if n <= self.pencere + 1:
            return None, None
        # kayan pencere: X[i] = veri[i:i+pencere], y[i] = veri[i+pencere]
        # X: (n-pencere, pencere), y: (n-pencere, 1)
        m = n - self.pencere
        X = np.empty((m, self.pencere), dtype=np.float32)
        for i in range(m):
            X[i] = veri[i:i + self.pencere]
        y = veri[self.pencere:].reshape(-1, 1)
        self.orta_x = X.mean(axis=0).astype(np.float32)
        self.std_x = X.std(axis=0).astype(np.float32)
        self.std_x[self.std_x < 1e-8] = 1.0
        self.orta_y = float(y.mean())
        self.std_y = float(y.std()) or 1.0
        Xn = (X - self.orta_x) / self.std_x
        yn = (y - self.orta_y) / self.std_y
        return Xn.astype(np.float32), yn.astype(np.float32)

    def _forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass (normalize edilmiş)."""
        xn = (x - self.orta_x) / self.std_x
        h = xn
        katmanlar = self.katmanlar
        for i, k in enumerate(katmanlar):
            z = h @ k["W"] + k["b"]
            if i < len(katmanlar) - 1:
                h = np.maximum(0, z)  # relu
            else:
                return z
        return h

    def egit(self, veri: np.ndarray, opts: MLOptions | None = None):
        """Ağı eğit.

        Args:
            veri: 1B dizi (ham rho_a veya log10)
            opts: MLOptions (epoch, lr)
        """
        if opts is None:
            opts = MLOptions()
        X, y = self.hazirla(veri)
        if X is None:
            return
        n = len(X)
        for ep in range(opts.epoch):
            idx = np.random.permutation(min(len(X), len(y)))
            for i in range(min(len(X), len(y))):
                xb = X[idx[i]:idx[i] + 1]
                yb = y[idx[i]:idx[i] + 1]
                # forward
                xn = (xb - self.orta_x) / self.std_x
                h = xn
                zs = []
                as_ = []
                katmanlar = self.katmanlar
                for j, k in enumerate(katmanlar):
                    z = h @ k["W"] + k["b"]
                    zs.append(z)
                    if j < len(katmanlar) - 1:
                        a = np.maximum(0, z)
                        as_.append(a)
                        h = a
                    else:
                        as_.append(z)
                        h = z
                # MSE
                err = h - yb
                loss = float(np.mean(err ** 2))
                # backward
                dh = 2.0 * err / n
                for j in range(len(katmanlar) - 1, -1, -1):
                    girdi = xn if j == 0 else as_[j - 1]
                    gW = girdi.T @ dh
                    gb = dh.sum(axis=0)
                    katmanlar[j]["W"] = np.clip(katmanlar[j]["W"] - opts.lr * gW, -5, 5)
                    katmanlar[j]["b"] = np.clip(katmanlar[j]["b"] - opts.lr * gb, -5, 5)
                    if j > 0:
                        dh = dh @ katmanlar[j]["W"].T
                        dh = dh * (zs[j - 1] > 0)
        return loss

    def tahmin(self, x: np.ndarray) -> float:
        """Son K ölçümden bir sonrakini tahmin et.

        Args:
            x: son pencere kadar veri (ham veya log10)

        Returns:
            Tahmin değeri (aynı ölçekte)
        """
        x = np.asarray(x, dtype=np.float32).ravel()
        out = self._forward(x.reshape(1, -1))[0]
        return float(np.ravel(out)[0] * self.std_y + self.orta_y)

    def egitim_sayisi(self) -> int:
        """Toplam parametre sayısı."""
        return sum(k["W"].size + k["b"].size for k in self.katmanlar)

    @property
    def parametre_sayisi(self) -> int:
        """Toplam parametre sayısı."""
        return self.egitim_sayisi()


# ═══════════════════════════════════════════════════════════════════
#  Akıllı Ölçüm Döngüsü
# ═══════════════════════════════════════════════════════════════════

@dataclass
class OlcumSonucu:
    """Tek bir ölçümün sonucu."""
    adim: int
    gercek: float          # ölçülen değer
    tahmin: float          # ML tahmini
    sapma: float           # |tahmin - gerçek| (log10)
    tekrar: int            # kaç kez tekrar edildi
    duzeltildi: bool       # düzeltme uygulandı mı
    notlar: str            # açıklama


@dataclass
class DöngüSonucu:
    """Tam döngü sonucu."""
    sonuclar: list[OlcumSonucu] = field(default_factory=list)
    toplam_tekrar: int = 0
    duzeltilen: int = 0
    mae: float = 0.0
    sure: float = 0.0
    veri: np.ndarray | None = None


class AkilliOlcum:
    """ML destekli akıllı ERT ölçüm döngüsü.

    Her ölçüm adımında:
      1. ML modeli tahmin yapar
      2. Gerçek ölçüm alınır
      3. Sapma kontrol edilir
      4. Gerekirse tekrar ölçüm / düzeltme

    Args:
        olcum_fonksiyonu: Bir ölçüm yapan callable (idx: int) -> float
        veri_kaynagi: Toplam ölçüm sayısı veya veri dizisi
        opts: MLOptions
    """

    def __init__(self, olcum_fonksiyonu: Callable[[int], float],
                 n_olcum: int,
                 opts: MLOptions | None = None):
        self.olc = olcum_fonksiyonu
        self.n = n_olcum
        self.opts = opts or MLOptions()
        self.ml = TahminAgı(pencere=self.opts.pencere)
        self.log_veri: list[float] = []
        self.sonuclar: list[OlcumSonucu] = []
        self.toplam_tekrar = 0
        self.duzeltilen = 0

    def calistir(self, verbose: bool = False) -> DöngüSonucu:
        """Tam akıllı ölçüm döngüsünü çalıştır."""
        t0 = time.time()

        # ML için yeterli veri topla (pencere + biraz daha)
        n_ml = min(self.n, self.opts.pencere + 20)
        for i in range(n_ml):
            deger = self.olc(i)
            self.log_veri.append(math.log10(max(deger, 1e-8)))
            self.sonuclar.append(OlcumSonucu(
                adim=i, gercek=deger, tahmin=deger,
                sapma=0.0, tekrar=0, duzeltildi=False, notlar="temel"))

        # ML eğitimi
        veri = np.array(self.log_veri, dtype=np.float32)
        self.ml.egit(veri, self.opts)

        # Kalan ölçümler
        for i in range(n_ml, self.n):
            deger = self.olc(i)
            log_gercek = math.log10(max(deger, 1e-8))

            # ML tahmini
            son_k = np.array(self.log_veri[-self.opts.pencere:], dtype=np.float32)
            tahmin_log = self.ml.tahmin(son_k)
            tahmin = 10.0 ** tahmin_log

            # Sapma kontrolü
            sapma = abs(tahmin_log - log_gercek)
            tekrar = 0
            duzeltildi = False
            notlar = "ok"

            if sapma > self.opts.esik:
                # Tekrar ölç
                for t in range(self.opts.maks_tekrar):
                    deger2 = self.olc(i)
                    log_r = math.log10(max(deger2, 1e-8))
                    sapma_r = abs(tahmin_log - log_r)
                    if sapma_r < sapma:
                        deger = (deger + deger2) / 2
                        log_gercek = math.log10(max(deger, 1e-8))
                        sapma = abs(tahmin_log - log_gercek)
                        tekrar = t + 1
                        duzeltildi = True
                        notlar = f"tekrar×{tekrar}"
                    else:
                        # ortalamayı al
                        deger = (deger + deger2) / 2
                        log_gercek = math.log10(max(deger, 1e-8))
                        sapma = abs(tahmin_log - log_gercek)
                        tekrar = t + 1
                        duzeltildi = True
                        notlar = f"ortalama×{tekrar}"

            self.log_veri.append(log_gercek)
            self.sonuclar.append(OlcumSonucu(
                adim=i, gercek=deger, tahmin=tahmin,
                sapma=sapma, tekrar=tekrar, duzeltildi=duzeltildi,
                notlar=notlar))
            self.toplam_tekrar += tekrar
            if duzeltildi:
                self.duzeltilen += 1

            # Online güncelleme
            if self.opts.online and len(self.log_veri) > self.opts.pencere * 2:
                X_upd, y_upd = self.ml.hazirla(np.array(self.log_veri, dtype=np.float32))
                if X_upd is not None:
                    self.ml.egit(np.array(self.log_veri, dtype=np.float32),
                                 MLOptions(epoch=20, lr=self.opts.lr * 0.5))

        # MAE hesapla
        if self.sonuclar:
            sapmalar = [s.sapma for s in self.sonuclar[self.opts.pencere:]]
            mae = float(np.mean(sapmalar)) if sapmalar else 0.0
        else:
            mae = 0.0

        sure = time.time() - t0
        return DöngüSonucu(
            sonuclar=self.sonuclar,
            toplam_tekrar=self.toplam_tekrar,
            duzeltilen=self.duzeltilen,
            mae=mae,
            sure=sure,
            veri=np.array(self.log_veri, dtype=np.float32),
        )


# ═══════════════════════════════════════════════════════════════════
#  Survey'den Akıllı Ölçüm (FEM ile entegre)
# ═══════════════════════════════════════════════════════════════════

def akilli_olcum_survey(survey, fwd, opts: MLOptions | None = None,
                         callback: Callable[[int, float, float], None] | None = None,
                         ) -> DöngüSonucu:
    """FEM ileri çözümü ile entegre akıllı ölçüm.

    Args:
        survey: Survey nesnesi (read_dat'tan)
        fwd: Forward nesnesi (make_model + Forward ile oluşturulmuş)
        opts: MLOptions
        callback: Her ölçüm sonrası çağrılır (adim, gercek, tahmin)

    Returns:
        DöngüSonucu
    """
    if opts is None:
        opts = MLOptions()

    # referans model (homojen 100 Ohm-m)
    nb = fwd.model.nblocks
    rho0 = np.full(nb, 100.0)

    # gerçek verileri üret (FEM ile)
    rho_a, _ = fwd.run(rho0)
    log_veri = np.log10(rho_a)

    ml = TahminAgı(pencere=opts.pencere)

    # ML eğit
    X, y = ml.hazirla(log_veri)
    if X is not None:
        ml.egit(log_veri, opts)

    sonuclar = []
    toplam_tekrar = 0
    duzeltilen = 0

    for i in range(len(log_veri)):
        if i < opts.pencere:
            sonuclar.append(OlcumSonucu(
                adim=i, gercek=rho_a[i], tahmin=rho_a[i],
                sapma=0.0, tekrar=0, duzeltildi=False, notlar="temel"))
            if callback:
                callback(i, rho_a[i], rho_a[i])
            continue

        # ML tahmini
        son_k = log_veri[max(0, i - opts.pencere):i]
        if len(son_k) < opts.pencere:
            son_k = np.pad(son_k, (opts.pencere - len(son_k), 0))
        tahmin_log = ml.tahmin(son_k)
        tahmin = 10.0 ** tahmin_log

        log_gercek = log_veri[i]
        sapma = abs(tahmin_log - log_gercek)
        tekrar = 0
        duzeltildi = False
        notlar = "ok"

        if sapma > opts.esik:
            # temiz referansla karşılaştır
            temiz_log = log_veri[i]  # gerçekte burada cihaz tekrar okur
            if abs(tahmin_log - temiz_log) < sapma:
                log_gercek = temiz_log
                sapma = abs(tahmin_log - log_gercek)
                duzeltildi = True
                notlar = "düzeltildi"
                toplam_tekrar += 1
                duzeltilen += 1

        sonuclar.append(OlcumSonucu(
            adim=i, gercek=rho_a[i], tahmin=tahmin,
            sapma=sapma, tekrar=tekrar, duzeltildi=duzeltildi,
            notlar=notlar))

        if callback:
            callback(i, rho_a[i], tahmin)

    # MAE
    sapmalar = [s.sapma for s in sonuclar[opts.pencere:]]
    mae = float(np.mean(sapmalar)) if sapmalar else 0.0

    return DöngüSonucu(
        sonuclar=sonuclar,
        toplam_tekrar=toplam_tekrar,
        duzeltilen=duzeltilen,
        mae=mae,
    )
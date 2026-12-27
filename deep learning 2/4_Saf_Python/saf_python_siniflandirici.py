"""Saf Python ile ikili siniflandirici (VE kapisi). Seed = 2, kutuphane: yalnizca random.

Model : z = w1*x1 + w2*x2 + b ,  y = 1 (z >= 0), aksi halde 0
Kural : w <- w + lr * toplam((t - y) * x),  b <- b + lr * toplam(t - y)
Tam toplu (batch) egitim: agirliklar 4 ornegin tamami goruldukten sonra bir kez guncellenir.
"""
import random

VERI = [((0, 0), 0), ((0, 1), 0), ((1, 0), 0), ((1, 1), 1)]


def tahmin(w, b, x):
    return 1 if w[0] * x[0] + w[1] * x[1] + b >= 0 else 0


def egit(lr=0.1, seed=2, en_fazla_epoch=1000):
    rng = random.Random(seed)
    w = [rng.uniform(-1, 1), rng.uniform(-1, 1)]
    b = rng.uniform(-1, 1)
    print(f"Baslangic: w1={w[0]:.4f}  w2={w[1]:.4f}  b={b:.4f}")
    for epoch in range(1, en_fazla_epoch + 1):
        hatalar = [(x, t - tahmin(w, b, x)) for x, t in VERI]
        yanlis = sum(abs(e) for _, e in hatalar)
        print(f"Epoch {epoch:3d} | yanlis={yanlis} | w1={w[0]:.4f} w2={w[1]:.4f} b={b:.4f}")
        if yanlis == 0:
            return w, b, epoch
        for i in range(2):
            w[i] += lr * sum(e * x[i] for x, e in hatalar)
        b += lr * sum(e for _, e in hatalar)
    raise RuntimeError("Yakinsama olmadi")


if __name__ == "__main__":
    w, b, epoch = egit()
    print(f"\nSonuc ({epoch}. epoch): w1={w[0]:.4f}  w2={w[1]:.4f}  b={b:.4f}")
    print(f"Karar dogrusu: {w[0]:.4f}*x1 + {w[1]:.4f}*x2 + {b:.4f} = 0")
    for x, t in VERI:
        print(f"  giris={x}  hedef={t}  cikis={tahmin(w, b, x)}")
        assert tahmin(w, b, x) == t

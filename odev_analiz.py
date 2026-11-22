"""
Marmara Üniversitesi Teknik Bilimler MYO
Elektronik-Otomasyon Bölümü - Yapay Zeka Operatörlüğü Programı
Öğrenci: Rabia KAYABAŞ | Öğrenci No: 363425002 | Seed: 2 (02)
Ödev: Bir Regresyon Probleminde Ağ Meta Parametrelerinin Ağ Performansına Etkisinin İncelenmesi
Hedef: y = 1 + sin(pi * p / 4),  -2 <= p <= 2 | Eğitim: 300 Epoch
"""

import os
from time import perf_counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------------- Klasör & Sabitler -------------------------------
os.makedirs("results/plots", exist_ok=True)

OGRENCI_NO = "363425002"
SEED = 2          # Okul numarasının son 2 hanesi (02)
EPOCHS = 300      # Resmi yönerge: 300 Epoch

p_egitim = np.linspace(-2, 2, 81).reshape(-1, 1)
p_cizim = np.linspace(-2, 2, 400).reshape(-1, 1)


def hedef(p):
    return 1.0 + np.sin(np.pi / 4.0 * p)


t_egitim = hedef(p_egitim)
t_cizim = hedef(p_cizim).ravel()
SS_TOT = float(np.sum((t_egitim - np.mean(t_egitim)) ** 2))


def r2_hesapla(y_true, y_pred):
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    return 1.0 - (ss_res / SS_TOT)


# ------------------------------- Aktivasyonlar & Türevleri -------------------------------
def aktivasyon_ileri(z, tip):
    if tip == "linear":
        return z
    elif tip == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))
    elif tip == "tanh":
        return np.tanh(z)
    elif tip == "relu":
        return np.maximum(0.0, z)
    elif tip == "leaky_relu":
        return np.where(z > 0, z, 0.01 * z)
    elif tip == "elu":
        return np.where(z > 0, z, np.exp(np.clip(z, -60, 60)) - 1.0)
    elif tip == "silu":
        sig = 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))
        return z * sig
    raise ValueError(f"Bilinmeyen aktivasyon: {tip}")


def aktivasyon_turev(z, a, tip):
    if tip == "linear":
        return np.ones_like(z)
    elif tip == "sigmoid":
        return a * (1.0 - a)
    elif tip == "tanh":
        return 1.0 - a ** 2
    elif tip == "relu":
        return (z > 0).astype(float)
    elif tip == "leaky_relu":
        return np.where(z > 0, 1.0, 0.01)
    elif tip == "elu":
        return np.where(z > 0, 1.0, a + 1.0)
    elif tip == "silu":
        sig = 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))
        return sig * (1.0 + z * (1.0 - sig))
    raise ValueError(f"Bilinmeyen aktivasyon: {tip}")


# ------------------------------- Ağırlık Başlatma (Normal / Uniform) -------------------------------
def agirlik_baslat(rng, fan_in, fan_out, dagilim):
    if dagilim == "normal":
        # Keras RandomNormal(mean=0.0, stddev=0.05) standardı
        return rng.normal(0.0, 0.05, size=(fan_in, fan_out))
    elif dagilim == "uniform":
        # Keras RandomUniform(minval=-0.05, maxval=0.05) standardı
        return rng.uniform(-0.05, 0.05, size=(fan_in, fan_out))
    raise ValueError(f"Bilinmeyen dağılım: {dagilim}")


# ------------------------------- Model Kurulum ve 300 Epoch Eğitim -------------------------------
def model_egit(aktivasyon, lr, optimizer_adi, dagilim, katman_sayisi, noron_sayisi):
    rng = np.random.default_rng(SEED)
    mimari = [1] + [noron_sayisi] * katman_sayisi + [1]
    L = len(mimari) - 1

    W, b = [], []
    for l in range(L):
        W.append(agirlik_baslat(rng, mimari[l], mimari[l + 1], dagilim))
        b.append(np.zeros((1, mimari[l + 1])))

    opt_key = optimizer_adi.lower()
    mW = [np.zeros_like(w) for w in W]
    vW = [np.zeros_like(w) for w in W]
    mb = [np.zeros_like(bi) for bi in b]
    vb = [np.zeros_like(bi) for bi in b]
    beta1, beta2, rho, eps = 0.9, 0.999, 0.9, 1e-7

    def ileri(X):
        A = [X]
        Z = []
        for l in range(L - 1):
            z = A[-1] @ W[l] + b[l]
            a = aktivasyon_ileri(z, aktivasyon)
            Z.append(z)
            A.append(a)
        z_out = A[-1] @ W[L - 1] + b[L - 1]
        Z.append(z_out)
        A.append(z_out)  # Çıkış katmanı lineer
        return Z, A

    N = len(p_egitim)
    mse_gecmis = np.zeros(EPOCHS + 1)
    r2_gecmis = np.zeros(EPOCHS + 1)
    cikis_gecmis = np.zeros((EPOCHS + 1, len(p_cizim)))

    _, A0 = ileri(p_egitim)
    mse_gecmis[0] = float(np.mean((t_egitim - A0[-1]) ** 2))
    r2_gecmis[0] = r2_hesapla(t_egitim, A0[-1])
    _, Ac0 = ileri(p_cizim)
    cikis_gecmis[0] = Ac0[-1].ravel()

    t0 = perf_counter()
    for ep in range(1, EPOCHS + 1):
        Z, A = ileri(p_egitim)
        # MSE türevi: d(MSE)/da = 2*(a - t)/N
        dZ = 2.0 * (A[-1] - t_egitim) / N
        dW = [None] * L
        db = [None] * L

        for l in reversed(range(L)):
            dW[l] = A[l].T @ dZ
            db[l] = np.sum(dZ, axis=0, keepdims=True)
            if l > 0:
                dA_prev = dZ @ W[l].T
                dZ = dA_prev * aktivasyon_turev(Z[l - 1], A[l], aktivasyon)

        for l in range(L):
            if opt_key == "sgd":
                W[l] -= lr * dW[l]
                b[l] -= lr * db[l]
            elif opt_key == "rmsprop":
                vW[l] = rho * vW[l] + (1.0 - rho) * (dW[l] ** 2)
                vb[l] = rho * vb[l] + (1.0 - rho) * (db[l] ** 2)
                W[l] -= lr * dW[l] / (np.sqrt(vW[l]) + eps)
                b[l] -= lr * db[l] / (np.sqrt(vb[l]) + eps)
            elif opt_key == "adam":
                mW[l] = beta1 * mW[l] + (1.0 - beta1) * dW[l]
                vW[l] = beta2 * vW[l] + (1.0 - beta2) * (dW[l] ** 2)
                mW_hat = mW[l] / (1.0 - beta1 ** ep)
                vW_hat = vW[l] / (1.0 - beta2 ** ep)
                W[l] -= lr * mW_hat / (np.sqrt(vW_hat) + eps)

                mb[l] = beta1 * mb[l] + (1.0 - beta1) * db[l]
                vb[l] = beta2 * vb[l] + (1.0 - beta2) * (db[l] ** 2)
                mb_hat = mb[l] / (1.0 - beta1 ** ep)
                vb_hat = vb[l] / (1.0 - beta2 ** ep)
                b[l] -= lr * mb_hat / (np.sqrt(vb_hat) + eps)

        _, A_ep = ileri(p_egitim)
        mse_gecmis[ep] = float(np.mean((t_egitim - A_ep[-1]) ** 2))
        r2_gecmis[ep] = r2_hesapla(t_egitim, A_ep[-1])
        _, Ac_ep = ileri(p_cizim)
        cikis_gecmis[ep] = Ac_ep[-1].ravel()

    sure = perf_counter() - t0
    son_mse = float(mse_gecmis[-1])
    son_rmse = float(np.sqrt(son_mse))
    son_r2 = float(r2_gecmis[-1])

    return {
        "MSE": son_mse,
        "RMSE": son_rmse,
        "R2": son_r2,
        "Sure": round(sure, 4),
        "mse_gecmis": mse_gecmis,
        "r2_gecmis": r2_gecmis,
        "cikis_gecmis": cikis_gecmis,
    }


# ------------------------------- En İyi Modelin 3 Grafiğini Çizme -------------------------------
def en_iyi_grafikleri_kaydet(tablo_no, baslik, kazanan_etiket, veri, alt_bilgi):
    epochlar = np.arange(EPOCHS + 1)

    # 1. Grafik: Epoch / MSE Error (log)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.semilogy(epochlar, np.maximum(veri["mse_gecmis"], 1e-12), color="#C0392B", lw=2)
    ax.set_title(f"{baslik} — En İyi: {kazanan_etiket}\nEpoch / MSE Error (Logaritmik Eksen) | {alt_bilgi}", fontsize=10, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Hatası (log)")
    ax.grid(alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig(f"results/plots/tablo{tablo_no}_1_mse_log.png", dpi=200)
    plt.close()

    # 2. Grafik: Epoch / Hedef-Çıkış (Seçili Epoch'larda Eğri Gelişimi + 300. Epoch)
    secili_ep = [0, 10, 25, 50, 100, 150, 200, 300]
    fig, axs = plt.subplots(2, 4, figsize=(14, 6.2), sharex=True, sharey=True)
    for ax, ep in zip(axs.flat, secili_ep):
        ax.plot(p_cizim, t_cizim, color="#1F3A5F", lw=2, label="Hedef")
        ax.plot(p_cizim, veri["cikis_gecmis"][ep], color="#C0392B", lw=2, label="Ağ Çıkışı")
        ax.set_title(f"Epoch {ep} (MSE={veri['mse_gecmis'][ep]:.4f})", fontsize=9)
        ax.set_ylim(-0.3, 2.3)
        ax.grid(alpha=0.3)
    axs.flat[0].legend(loc="upper left", fontsize=8)
    for ax in axs[-1]:
        ax.set_xlabel("p (Giriş)")
    for ax in axs[:, 0]:
        ax.set_ylabel("y (Çıkış)")
    fig.suptitle(f"{baslik} — En İyi: {kazanan_etiket}\nEpoch / Hedef-Çıkış Eğrileri | {alt_bilgi}", fontsize=10.5, fontweight="bold")
    plt.tight_layout(rect=(0, 0, 1, 0.92))
    plt.savefig(f"results/plots/tablo{tablo_no}_2_hedef_cikis.png", dpi=200)
    plt.close()

    # 3. Grafik: Epoch / R2 Grafiği
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(epochlar, veri["r2_gecmis"], color="#1E8449", lw=2)
    ax.axhline(1.0, color="gray", linestyle="--", lw=1, label="İdeal R² = 1.0")
    ax.set_title(f"{baslik} — En İyi: {kazanan_etiket}\nEpoch / R² Değişimi (Son R² = {veri['R2']:.4f}) | {alt_bilgi}", fontsize=10, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("R² (Determinasyon Katsayısı)")
    ax.set_ylim(min(-0.2, float(np.min(veri["r2_gecmis"])) - 0.05), 1.05)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"results/plots/tablo{tablo_no}_3_r2.png", dpi=200)
    plt.close()


# ------------------------------- Ana Deney Akışı (Seçenek A: Kazananı Taşıyarak) -------------------------------
if __name__ == "__main__":
    # Başlangıç sabitleri (Tablo 1 yönergesindeki başlangıç değerleri)
    en_iyi_akt = "relu"
    en_iyi_lr = 0.1
    en_iyi_opt = "SGD"
    en_iyi_dag = "normal"
    en_iyi_katman = 1
    en_iyi_noron = 2

    tum_satirlar = []

    def tablo_calistir(tablo_no, tablo_baslik, adaylar, degisen_alan):
        global en_iyi_akt, en_iyi_lr, en_iyi_opt, en_iyi_dag, en_iyi_katman, en_iyi_noron
        sonuclar = {}
        for gorunen_ad, deger in adaylar:
            kwargs = dict(
                aktivasyon=en_iyi_akt,
                lr=en_iyi_lr,
                optimizer_adi=en_iyi_opt,
                dagilim=en_iyi_dag,
                katman_sayisi=en_iyi_katman,
                noron_sayisi=en_iyi_noron,
            )
            kwargs[degisen_alan] = deger
            sonuclar[gorunen_ad] = (deger, model_egit(**kwargs))

        # En düşük MSE (veya en yüksek R2) vereni bul
        kazanan_ad, (kazanan_deger, kazanan_veri) = min(sonuclar.items(), key=lambda x: x[1][1]["MSE"])

        # Kazananı sonraki tablolar için kilitle
        if degisen_alan == "aktivasyon":
            en_iyi_akt = kazanan_deger
        elif degisen_alan == "lr":
            en_iyi_lr = kazanan_deger
        elif degisen_alan == "optimizer_adi":
            en_iyi_opt = kazanan_deger
        elif degisen_alan == "dagilim":
            en_iyi_dag = kazanan_deger
        elif degisen_alan == "katman_sayisi":
            en_iyi_katman = kazanan_deger
        elif degisen_alan == "noron_sayisi":
            en_iyi_noron = kazanan_deger

        alt_bilgi = f"No:{OGRENCI_NO} | Seed:{SEED} | Epoch:{EPOCHS}"
        en_iyi_grafikleri_kaydet(tablo_no, tablo_baslik, kazanan_ad, kazanan_veri, alt_bilgi)

        print(f"\n==================== {tablo_baslik} ====================")
        print(f"{'Parametre':<22} | {'MSE':<12} | {'RMSE':<12} | {'R2':<10} | {'Süre (sn)':<10} | {'Durum'}")
        print("-" * 82)
        for gorunen_ad, (deger, v) in sonuclar.items():
            isaret = "<-- EN İYİ (BOLD)" if gorunen_ad == kazanan_ad else ""
            print(f"{gorunen_ad:<22} | {v['MSE']:<12.6f} | {v['RMSE']:<12.6f} | {v['R2']:<10.6f} | {v['Sure']:<10.4f} | {isaret}")
            tum_satirlar.append({
                "Tablo": tablo_baslik,
                "Parametre": gorunen_ad,
                "MSE": round(v["MSE"], 6),
                "RMSE": round(v["RMSE"], 6),
                "R2": round(v["R2"], 6),
                "Sure_sn": v["Sure"],
                "En_Iyi": (gorunen_ad == kazanan_ad),
            })

    # TABLO 1: Aktivasyon Fonksiyonları
    tablo_calistir(
        1,
        "Tablo 1. Aktivasyon Fonksiyonlarının Değişimi",
        [
            ("Lineer", "linear"),
            ("Sigmoid", "sigmoid"),
            ("Hiperbolik Tanjant", "tanh"),
            ("ReLU", "relu"),
            ("LeakyReLU", "leaky_relu"),
            ("ELU", "elu"),
            ("SİLU", "silu"),
        ],
        "aktivasyon",
    )

    # TABLO 2: Öğrenme Oranı (LR)
    tablo_calistir(
        2,
        "Tablo 2. Öğrenme Oranının (LR) Değişimi",
        [("0.1", 0.1), ("0.01", 0.01), ("0.001", 0.001)],
        "lr",
    )

    # TABLO 3: Öğrenme Oranı Ayar Yöntemi (Optimizer)
    tablo_calistir(
        3,
        "Tablo 3. Öğrenme Oranı Ayar Yönteminin (Optimizer) Değişimi",
        [("SGD", "SGD"), ("RMSProp", "RMSProp"), ("ADAM", "ADAM")],
        "optimizer_adi",
    )

    # TABLO 4: Başlangıç Ağırlık Olasılık Dağılımları
    tablo_calistir(
        4,
        "Tablo 4. Başlangıç Değerleri Olasılık Dağılımının Değişimi",
        [("normal", "normal"), ("uniform", "uniform")],
        "dagilim",
    )

    # TABLO 5: Gizli Katman Sayısı
    tablo_calistir(
        5,
        "Tablo 5. Gizli Katman Sayısının Değişimi",
        [("1", 1), ("2", 2), ("5", 5), ("10", 10), ("20", 20)],
        "katman_sayisi",
    )

    # TABLO 6: Gizli Katmandaki Nöron Sayısı
    tablo_calistir(
        6,
        "Tablo 6. Gizli Katmandaki Nöron Sayısının Değişimi",
        [("2", 2), ("5", 5), ("10", 10), ("20", 20), ("50", 50)],
        "noron_sayisi",
    )

    pd.DataFrame(tum_satirlar).to_csv("results/resmi_odev_tablolari.csv", index=False)
    print("\nTüm tablolar 'results/resmi_odev_tablolari.csv' ve 18 adet grafik 'results/plots/' klasörüne kaydedildi.")
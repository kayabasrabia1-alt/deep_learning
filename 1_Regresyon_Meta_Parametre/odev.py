import tensorflow as tf
from tensorflow.keras.models import Sequential # yapay sinir ağlarını katman katman üst üste kurmamızı sağlar.
from tensorflow.keras.layers import Dense, LeakyReLU ,ELU #dense: yapay sinir ağlarında tam bağlı katman oluşturmamızı sağlar.bu katmandaki nöronlar bir önceki katmandaki yüm nöronlara bağlanır.
#leakyRelu: negatif deperleri sızdrımaz bir eğim bırakıp tamamen ölmesini engellelr.
#
from tensorflow.keras.optimizers import SGD, RMSprop, Adam 
#sgd:gradyan inmeli optimizasyon yöntemi
#RMSprop: gradyanların ortalamasını uyarlayan optimazsyon türü
# adam: hem geçmiş adım hareketlerini hem gradyan büyüklüğü ile optimize eder
from sklearn.metrics import r2_score
import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import time

def model_egit(aktivasyon='relu', ogrenme_orani=0.01, optimizer_tipi='sgd',
               gizli_katman_sayisi=1, noron_sayisi=2, dagilim='normal',
               X_train=None, y_train=None, seed_degeri=2,
               callbacks=None, model_dondur=False):

    tf.keras.utils.set_random_seed(seed_degeri)

    if dagilim == 'normal':
        intializer = tf.keras.initializers.RandomNormal(mean=0.0, stddev=0.05, seed=seed_degeri)
    elif dagilim == 'uniform':
        intializer = tf.keras.initializers.RandomUniform(minval=-0.05, maxval=0.05, seed=seed_degeri)
    else:
        intializer = 'glorot_uniform' # ağırlık başlatıcıyı seçmiş olduk.

    model = Sequential()
    act= 'linear' if aktivasyon in ['lineer', 'linear'] else aktivasyon

    for i in range(gizli_katman_sayisi):
        if i ==0:
            if aktivasyon == 'leaky_relu':
                model.add(Dense(noron_sayisi, kernel_initializer=intializer, input_dim=X_train.shape[1]))
                model.add(LeakyReLU())
            else:
                act = 'linear' if aktivasyon == 'lineer' else aktivasyon
                model.add(Dense(noron_sayisi, activation=act, kernel_initializer=intializer, input_dim=X_train.shape[1]))
        else:
            if aktivasyon == 'leaky_relu':
                model.add(Dense(noron_sayisi, kernel_initializer=intializer))
                model.add(LeakyReLU())
            elif aktivasyon == 'elu':
                model.add(Dense(noron_sayisi, activation='elu', kernel_initializer=intializer))
            else:
                act = 'linear' if aktivasyon == 'lineer' else aktivasyon
                model.add(Dense(noron_sayisi, activation=act, kernel_initializer=intializer))

    model.add(Dense(1, activation='linear', kernel_initializer=intializer))#çıkış katmanı 


    opt_lower = optimizer_tipi.lower()
    if opt_lower=='sgd':
        opt = SGD(learning_rate=ogrenme_orani)
    elif opt_lower in ['rmsprop', 'rms']:
        opt =RMSprop(learning_rate=ogrenme_orani)
    elif opt_lower =='adam':
        opt = Adam(learning_rate=ogrenme_orani)
    else:
        raise ValueError(f"Bilinmeyen optimizer: {optimizer_tipi}") # sessizce SGD'ye dusmesin

    model.compile(optimizer=opt, loss='mse', metrics=['mse'])

    baslangic_zamani= time.time()#süre ölçümü başlatıyoruz

    history = model.fit(X_train, y_train, epochs=300, verbose=0, callbacks=callbacks)# model300 epoch kadar eğitiliyor ekranda kalabalık olmasın diye verbose 0 yaptık

    bitis_zamani = time.time()
    egitim_suresi = bitis_zamani - baslangic_zamani

    y_pred = model.predict(X_train, verbose=0)
    mse_sonuc = np.mean((y_train - y_pred)**2)
    r2_sonuc = r2_score(y_train, y_pred)

    if model_dondur:
        return mse_sonuc, r2_sonuc, egitim_suresi, history, y_pred
    return mse_sonuc, r2_sonuc, egitim_suresi, history




seed_degeri = 2
np.random.seed(seed_degeri)
tf.keras.utils.set_random_seed(seed_degeri)


p = np.linspace(-2, 2, 200)
# Hedef değerlerin formüle göre hesaplanması
y = 1 + np.sin((np.pi * p) / 4)
X_train = p.reshape(-1, 1)
y_train = y.reshape(-1, 1)

CIKTI = "odev_ciktilar"
os.makedirs(CIKTI, exist_ok=True)
sonuclar = []  # butun deneylerin sonuclari burada toplanir

# tablolarda degisen parametre disindaki sabit ayarlar
SABIT = dict(aktivasyon='relu', ogrenme_orani=0.1, optimizer_tipi='sgd',
             gizli_katman_sayisi=1, noron_sayisi=2, dagilim='normal')

TABLOLAR = [
    ("TABLO 1: Aktivasyon Fonksiyonları", 'aktivasyon', ['lineer', 'sigmoid', 'tanh', 'relu', 'leaky_relu', 'elu', 'silu']),
    ("TABLO 2: Öğrenme Oranları", 'ogrenme_orani', [0.1, 0.01, 0.001]),
    ("TABLO 3: Optimizasyon Yöntemleri", 'optimizer_tipi', ['SGD', 'RMSProp', 'ADAM']),
    ("TABLO 4: Başlangıç Ağırlık Dağılımları", 'dagilim', ['normal', 'uniform']),
    ("TABLO 5: Gizli Katman Sayısı", 'gizli_katman_sayisi', [1, 2, 5, 10, 20]),
    ("TABLO 6: Gizli Katmandaki Nöron Sayısı", 'noron_sayisi', [2, 5, 10, 20, 50]),
]

for baslik, anahtar, degerler in TABLOLAR:
    print(f"\n--- {baslik} ---")
    for deger in degerler:
        ayar = dict(SABIT)
        ayar[anahtar] = deger
        mse, r2, sure, _ = model_egit(**ayar, X_train=X_train, y_train=y_train, seed_degeri=seed_degeri)
        assert mse >= 0 and r2 <= 1.0, "Mantıksız sonuç!"  # MSE negatif, R2 1'den büyük olamaz
        print(f"{str(deger):<12} | MSE: {mse:.5f} | R2: {r2:.5f} | Süre: {sure:.2f} sn")
        sonuclar.append(dict(Tablo=baslik, Parametre=deger, MSE=float(mse), R2=float(r2), Sure_sn=sure, ayar=ayar))

with open(f"{CIKTI}/tablolar.csv", "w", newline="", encoding="utf-8-sig") as f:
    yaz = csv.DictWriter(f, ["Tablo", "Parametre", "MSE", "R2", "Sure_sn"], extrasaction="ignore")
    yaz.writeheader()
    yaz.writerows(sonuclar)

# --- En iyi model: tablolardaki en düşük MSE'li ayar, aynı seed ile yeniden eğitilir ---
en_iyi = min(sonuclar, key=lambda s: s["MSE"])
print(f"\nEn iyi model: {en_iyi['Tablo']} -> {en_iyi['Parametre']} | ayar: {en_iyi['ayar']}")


class R2Kaydet(tf.keras.callbacks.Callback):  # her epoch sonunda gerçek R2 hesaplanır
    def __init__(self):
        super().__init__()
        self.r2 = []

    def on_epoch_end(self, epoch, logs=None):
        self.r2.append(r2_score(y_train, self.model(X_train, training=False).numpy()))


r2_izleyici = R2Kaydet()
mse, r2, sure, history, y_tahmin = model_egit(**en_iyi["ayar"], X_train=X_train, y_train=y_train,
                                    seed_degeri=seed_degeri, callbacks=[r2_izleyici], model_dondur=True)

loss_values = history.history["loss"]
epochs = range(1, len(loss_values) + 1)


def grafik(dosya, baslik, x_etiket, y_etiket, cizgiler, log=False):
    plt.figure(figsize=(8, 5))
    for x, y_deger, ad in cizgiler:
        plt.plot(x, y_deger, linewidth=2, label=ad)
    if log:
        plt.yscale("log")
    plt.title(baslik)
    plt.xlabel(x_etiket)
    plt.ylabel(y_etiket)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f"{CIKTI}/{dosya}", dpi=200)
    plt.close()


grafik("epoch_mse_log.png", "Epoch / MSE (logaritmik eksen)", "Epoch", "MSE", [(epochs, loss_values, "MSE")], log=True)
grafik("r2_gelisim.png", "Epoch / R2", "Epoch", "R2 Skoru", [(epochs, r2_izleyici.r2, "R2")])
grafik("hedef_cikis_karsilastirma.png", "Hedef ve Ağ Çıkışı", "p (giriş)", "Çıkış",
       [(p, y, "Hedef"), (p, y_tahmin.ravel(), "Ağ çıkışı")])
print(f"Son MSE: {mse:.6f} | Son R2: {r2:.6f}")
print(f"Tablo ve grafikler '{CIKTI}' klasörüne kaydedildi.")

import os
import time
import pandas as pd
import numpy as np
import keras
from keras import layers, initializers, optimizers
import matplotlib.pyplot as plt
from matplotlib import cm

# ==============================================================================
# DENEY SABİTLERİ VE VERİ SETİ TANIMI
# ==============================================================================
RANDOM_SEED = 2
TOTAL_EPOCHS = 1000
BASE_HIDDEN_UNITS = [10]
BASE_LR = 0.01
BASE_OPTIMIZER = "adam"
BASE_INIT = "normal"
OUTPUT_ROOT = "regresyon_deney_sonuclari"


def target_function(x_val):
    """Yaklaşım yapılacak hedef fonksiyon: g(p) = 1 + sin(pi * p / 4)"""
    return 1.0 + np.sin((np.pi / 4.0) * x_val)


def half_mse_loss(y_true, y_pred):
    """Yarım Ortalama Kare Hata: L = 0.5 * (t - a)^2"""
    return 0.5 * keras.ops.mean(keras.ops.square(y_true - y_pred), axis=-1)


# Eğitim (-2 ile 2 arası 81 nokta) ve çizim (400 nokta) verileri
x_train = np.linspace(-2.0, 2.0, 81, dtype=np.float32).reshape(-1, 1)
y_train = target_function(x_train).astype(np.float32)

x_grid = np.linspace(-2.0, 2.0, 400, dtype=np.float32).reshape(-1, 1)
y_grid = target_function(x_grid).ravel()


# ==============================================================================
# EĞİTİM TAKİP CALLBACK SINIFI
# ==============================================================================
class EgitimIzleyici(keras.callbacks.Callback):
    def __init__(self, x_eval, y_eval, x_curve, log_period=250):
        super().__init__()
        self.x_eval = x_eval
        self.y_eval = y_eval
        self.x_curve = x_curve
        self.log_period = log_period
        self.loss_history = []
        self.curve_snapshots = []

    def _record_step(self):
        preds_train = self.model(self.x_eval, training=False)
        current_loss = float(keras.ops.mean(half_mse_loss(self.y_eval, preds_train)))
        current_curve = self.model(self.x_curve, training=False).numpy().ravel()
        self.loss_history.append(current_loss)
        self.curve_snapshots.append(current_curve)
        return current_loss

    def on_train_begin(self, logs=None):
        init_loss = self._record_step()
        print(f"  [Başlangıç] Epoch    0 | Kayıp (Loss): {init_loss:.6f}")

    def on_epoch_end(self, epoch, logs=None):
        step_loss = self._record_step()
        step_num = epoch + 1
        if step_num % self.log_period == 0 or step_num == TOTAL_EPOCHS:
            print(f"  [İlerleme ] Epoch {step_num:4d} | Kayıp (Loss): {step_loss:.6f}")


# ==============================================================================
# ANA DENEY YÖNETİCİ SINIFI
# ==============================================================================
class SinusYaklasimDeneyi:
    def __init__(self, seed=RANDOM_SEED, epochs=TOTAL_EPOCHS, out_dir=OUTPUT_ROOT):
        self.seed = seed
        self.epochs = epochs
        self.out_dir = out_dir
        os.makedirs(self.out_dir, exist_ok=True)
        self.records = []

    def _create_initializer(self, dist_name):
        dist = dist_name.lower().strip()
        if dist == "normal":
            return initializers.RandomNormal(mean=0.0, stddev=0.2, seed=self.seed)
        if dist == "uniform":
            return initializers.RandomUniform(minval=-0.2, maxval=0.2, seed=self.seed)
        raise ValueError(f"Desteklenmeyen başlangıç dağılımı: {dist_name}")

    def _create_optimizer(self, opt_name, lr):
        opt = opt_name.lower().strip()
        if opt == "sgd":
            return optimizers.SGD(learning_rate=lr), "SGD"
        if opt == "adam":
            return optimizers.Adam(learning_rate=lr), "Adam"
        if opt == "rmsprop":
            return optimizers.RMSprop(learning_rate=lr), "RMSprop"
        raise ValueError(f"Desteklenmeyen optimizer: {opt_name}")

    def _build_network(self, hidden_units, activation_name, init_dist):
        keras.utils.set_random_seed(self.seed)
        kernel_init = self._create_initializer(init_dist)
        bias_init = initializers.Zeros()

        net = keras.Sequential(name="MLP_Regresyon")
        net.add(layers.Input(shape=(1,), name="giris_katmani"))

        act = activation_name.lower().strip()
        for idx, units in enumerate(hidden_units, start=1):
            net.add(layers.Dense(
                units,
                kernel_initializer=kernel_init,
                bias_initializer=bias_init,
                name=f"gizli_katman_{idx}"
            ))
            if act == "prelu":
                net.add(layers.PReLU(name=f"prelu_{idx}"))
            elif act == "leaky_relu":
                net.add(layers.LeakyReLU(negative_slope=0.01, name=f"leaky_relu_{idx}"))
            else:
                net.add(layers.Activation(act, name=f"akt_{act}_{idx}"))

        net.add(layers.Dense(
            1,
            activation="linear",
            kernel_initializer=kernel_init,
            bias_initializer=bias_init,
            name="lineer_cikis"
        ))
        return net

    def _save_experiment_plots(self, exp_folder, title_info, losses, snapshots):
        os.makedirs(exp_folder, exist_ok=True)
        ep_axis = np.arange(len(losses))

        # 1. Görsel: Kayıp (Loss) Değişimi (Normal ve Log Ölçek)
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
        axes[0].plot(ep_axis, losses, color="#0F4C81", linewidth=1.8)
        axes[0].set_title("Eğitim Kaybı (Doğrusal Ölçek)", fontsize=10.5, fontweight="bold")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Yarım MSE  [0.5 * (t - a)²]")
        axes[0].grid(True, linestyle=":", alpha=0.6)

        safe_losses = np.maximum(losses, 1e-12)
        axes[1].semilogy(ep_axis, safe_losses, color="#D95F02", linewidth=1.8)
        axes[1].set_title("Eğitim Kaybı (Logaritmik Ölçek)", fontsize=10.5, fontweight="bold")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Log Yarım MSE")
        axes[1].grid(True, linestyle=":", alpha=0.6)

        fig.suptitle(title_info, fontsize=10, bbox=dict(boxstyle="round,pad=0.35", facecolor="#F4F6F9", edgecolor="#9AA5B1"))
        fig.tight_layout(rect=(0, 0, 1, 0.88))
        plt.savefig(os.path.join(exp_folder, "kayip_grafigi.png"), dpi=150)
        plt.close(fig)

        # 2. Görsel: Seçili Epoch'larda Fonksiyon Yaklaşımı
        checkpoints = [0, 5, 25, 100, 250, 500, 750, self.epochs]
        checkpoints = [c for c in checkpoints if c < len(snapshots)]
        fig, axes = plt.subplots(2, 4, figsize=(15, 6.8), sharex=True, sharey=True)
        for ax, ep in zip(axes.flat, checkpoints):
            ax.plot(x_grid, y_grid, color="#1B263B", linewidth=2.0, label="Hedef g(p)")
            ax.plot(x_grid, snapshots[ep], color="#D95F02", linestyle="--", linewidth=2.0, label="Model Tahmini")
            ax.scatter(x_train[::5], y_train[::5], color="#1B263B", s=12, alpha=0.55)
            ax.set_title(f"Epoch {ep} | Loss: {losses[ep]:.5f}", fontsize=9.5)
            ax.grid(True, linestyle=":", alpha=0.5)
        axes[0, 0].legend(loc="upper left", fontsize=8)
        for ax in axes[-1, :]:
            ax.set_xlabel("Giriş (p)")
        for ax in axes[:, 0]:
            ax.set_ylabel("Çıkış g(p)")
        fig.suptitle(title_info, fontsize=10, bbox=dict(boxstyle="round,pad=0.35", facecolor="#F4F6F9", edgecolor="#9AA5B1"))
        fig.tight_layout(rect=(0, 0, 1, 0.90))
        plt.savefig(os.path.join(exp_folder, "epoch_adimlari.png"), dpi=150)
        plt.close(fig)

        # 3. Görsel: Tüm Epoch'ların Evrimi
        fig, ax = plt.subplots(figsize=(8.5, 5.2))
        sample_epochs = np.linspace(0, len(snapshots) - 1, 80, dtype=int)
        palette = cm.plasma(np.linspace(0.1, 0.92, len(sample_epochs)))
        for clr, ep in zip(palette, sample_epochs):
            ax.plot(x_grid, snapshots[ep], color=clr, linewidth=0.9, alpha=0.75)
        ax.plot(x_grid, y_grid, color="#000000", linewidth=2.5, label="Hedef: 1 + sin(πp/4)")
        cbar = fig.colorbar(cm.ScalarMappable(cmap="plasma", norm=plt.Normalize(0, self.epochs)), ax=ax)
        cbar.set_label("Epoch Sayısı")
        ax.set_title("Eğitim Sürecinde Tahmin Eğrisinin Yakınsaması", fontsize=11, fontweight="bold")
        ax.set_xlabel("Giriş (p)")
        ax.set_ylabel("Çıkış")
        ax.legend(loc="upper left")
        ax.grid(True, linestyle=":", alpha=0.5)
        fig.suptitle(title_info, fontsize=9.5, bbox=dict(boxstyle="round,pad=0.35", facecolor="#F4F6F9", edgecolor="#9AA5B1"))
        fig.tight_layout(rect=(0, 0, 1, 0.89))
        plt.savefig(os.path.join(exp_folder, "egri_uyumu.png"), dpi=150)
        plt.close(fig)

    def run_single(self, category, label, activation="relu", lr=BASE_LR, opt_name=BASE_OPTIMIZER, init_dist=BASE_INIT):
        print(f"\n>>> Deney Başladı: [{category}] -> {label}")
        model = self._build_network(BASE_HIDDEN_UNITS, activation, init_dist)
        optimizer, opt_label = self._create_optimizer(opt_name, lr)
        model.compile(optimizer=optimizer, loss=half_mse_loss)

        tracker = EgitimIzleyici(x_train, y_train, x_grid, log_period=250)
        start_t = time.perf_counter()
        model.fit(
            x_train,
            y_train,
            epochs=self.epochs,
            batch_size=len(x_train),
            shuffle=False,
            callbacks=[tracker],
            verbose=0
        )
        elapsed = time.perf_counter() - start_t

        losses = np.array(tracker.loss_history)
        snapshots = np.array(tracker.curve_snapshots)
        final_loss = float(losses[-1])
        best_loss = float(np.min(losses))

        final_preds = model(x_train, training=False).numpy()
        rmse_val = float(np.sqrt(np.mean((y_train - final_preds) ** 2)))

        # Anormal sonuç kontrolü
        if not np.isfinite(final_loss) or not np.isfinite(rmse_val):
            status = "HATA: NaN/Inf"
        elif final_loss > 0.15:
            status = "UYARI: Yüksek Kayıp"
        else:
            status = "BAŞARILI"

        print(f"  [Tamamlandı] Durum: {status} | Son Loss: {final_loss:.6f} | Min Loss: {best_loss:.6f} | RMSE: {rmse_val:.6f} | Süre: {elapsed:.2f} sn")

        arch_str = "-".join(map(str, [1, *BASE_HIDDEN_UNITS, 1]))
        header_text = (
            f"Kategori: {category} | Parametre: {label} | Mimari: {arch_str} | Seed: {self.seed}\n"
            f"Aktivasyon: {activation} | Optimizer: {opt_label} (LR={lr}) | Başlangıç: {init_dist} | Son Loss: {final_loss:.6f}"
        )
        folder_path = os.path.join(self.out_dir, f"{category}_{label}")
        self._save_experiment_plots(folder_path, header_text, losses, snapshots)

        self.records.append({
            "Kategori": category,
            "Parametre": label,
            "Aktivasyon": activation,
            "Ogrenme_Orani": lr,
            "Optimizer": opt_label,
            "Baslangic_Dagilimi": init_dist,
            "Epoch": self.epochs,
            "Son_Loss": round(final_loss, 6),
            "Min_Loss": round(best_loss, 6),
            "RMSE": round(rmse_val, 6),
            "Sure_sn": round(elapsed, 3),
            "Durum": status,
        })

    def save_summary_report_assets(self):
        df = pd.DataFrame(self.records)
        csv_path = os.path.join(self.out_dir, "karsilastirma_sonuclari.csv")
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")

        # 4 Grup için Özet RMSE Karşılaştırma Grafiği
        groups = [
            ("1_Aktivasyon", "1. Aktivasyon Fonksiyonları (RMSE)"),
            ("2_OgrenmeOrani", "2. Öğrenme Oranları (RMSE)"),
            ("3_Optimizer", "3. Optimizasyon Algoritmaları (RMSE)"),
            ("4_Baslangic", "4. Başlangıç Ağırlık Dağılımı (RMSE)"),
        ]
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8))
        fig.suptitle(f"Hiperparametre Karşılaştırma Özeti — RMSE (Seed = {self.seed}, {self.epochs} Epoch)", fontsize=12.5, fontweight="bold")

        for ax, (cat, title) in zip(axes.flat, groups):
            sub = df[df["Kategori"] == cat]
            names = sub["Parametre"].tolist()
            vals = sub["RMSE"].tolist()
            best_idx = int(np.argmin(vals))
            colors = ["#1B9E77" if i == best_idx else "#8DA0CB" for i in range(len(vals))]

            bars = ax.bar(names, vals, color=colors, edgecolor="#2B2D42", width=0.52)
            ax.set_title(title, fontsize=10.5, fontweight="bold")
            ax.set_ylabel("RMSE Hatası")
            ax.set_ylim(0, max(vals) * 1.2)
            ax.grid(axis="y", linestyle="--", alpha=0.45)

            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v + max(vals) * 0.025, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5)

        fig.tight_layout(rect=(0, 0, 1, 0.94))
        summary_plot_path = os.path.join(self.out_dir, "ozet_rmse_grafigi.png")
        plt.savefig(summary_plot_path, dpi=160)
        plt.close(fig)

        print("\n" + "=" * 75)
        print(f"TÜM DENEYLER TAMAMLANDI (SEED = {self.seed})")
        print("=" * 75)
        print(df.to_string(index=False))
        print(f"\nTablo kaydedildi : {csv_path}")
        print(f"Özet grafik      : {summary_plot_path}")


if __name__ == "__main__":
    deney = SinusYaklasimDeneyi(seed=RANDOM_SEED, epochs=TOTAL_EPOCHS)

    # 1. Aktivasyon Fonksiyonları
    for akt in ["sigmoid", "tanh", "relu", "leaky_relu", "elu", "prelu", "silu"]:
        deney.run_single(category="1_Aktivasyon", label=akt, activation=akt)

    # 2. Öğrenme Oranları
    for lr_val in [0.001, 0.01, 0.1]:
        deney.run_single(category="2_OgrenmeOrani", label=f"lr_{lr_val}", lr=lr_val)

    # 3. Optimizasyon Algoritmaları
    for opt_val in ["sgd", "adam", "rmsprop"]:
        deney.run_single(category="3_Optimizer", label=opt_val, opt_name=opt_val)

    # 4. Başlangıç Dağılımları
    for init_val in ["normal", "uniform"]:
        deney.run_single(category="4_Baslangic", label=init_val, init_dist=init_val)

    deney.save_summary_report_assets()
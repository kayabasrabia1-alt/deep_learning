import os
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

CIKTI_KLASORU = "regresyon_deney_sonuclari"
CSV_DOSYASI = os.path.join(CIKTI_KLASORU, "karsilastirma_sonuclari.csv")
CIKTI_DOCX = "Rabia_Kayabas_Regresyon_Hiperparametre_Raporu.docx"


def hucre_arka_plan(cell, hex_renk):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_renk}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def tablo_kenarlik_ayarla(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="B0BEC5"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="0F4C81"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CFD8DC"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)


def tablo_ekle(doc, basliklar, satirlar, en_iyi_satir_idx):
    table = doc.add_table(rows=len(satirlar) + 1, cols=len(basliklar))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    tablo_kenarlik_ayarla(table)

    # Başlık satırı
    hdr_cells = table.rows[0].cells
    for j, baslik in enumerate(basliklar):
        hdr_cells[j].text = baslik
        hucre_arka_plan(hdr_cells[j], "0F4C81")
        p = hdr_cells[j].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.runs[0]
        run.bold = True
        run.font.size = Pt(9.5)
        run.font.color.rgb = RGBColor(255, 255, 255)

    # Veri satırları
    for i, veri in enumerate(satirlar):
        row_cells = table.rows[i + 1].cells
        bg = "E8F5E9" if i == en_iyi_satir_idx else ("F8FAFC" if i % 2 == 1 else "FFFFFF")
        for j, deger in enumerate(veri):
            row_cells[j].text = str(deger)
            hucre_arka_plan(row_cells[j], bg)
            p = row_cells[j].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
            run = p.runs[0]
            run.font.size = Pt(9.5)
            if i == en_iyi_satir_idx:
                run.bold = True
                run.font.color.rgb = RGBColor(27, 94, 32)
    doc.add_paragraph()


def gorsel_ekle(doc, dosya_yolu, aciklama, genislik_inch=6.2):
    if not os.path.exists(dosya_yolu):
        p = doc.add_paragraph(f"[Uyarı: Görsel bulunamadı -> {dosya_yolu}]")
        p.runs[0].italic = True
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_img = p_img.add_run()
    run_img.add_picture(dosya_yolu, width=Inches(genislik_inch))

    p_cap = doc.add_paragraph(aciklama)
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_cap = p_cap.runs[0]
    r_cap.italic = True
    r_cap.font.size = Pt(8.8)
    r_cap.font.color.rgb = RGBColor(80, 90, 100)


def rapor_olustur():
    if not os.path.exists(CSV_DOSYASI):
        raise FileNotFoundError(f"Önce deney kodunu çalıştırın. Bulunamayan dosya: {CSV_DOSYASI}")

    df = pd.read_csv(CSV_DOSYASI)
    doc = Document()

    # Sayfa kenar boşlukları
    for section in doc.sections:
        section.top_margin = Inches(0.75)
        section.bottom_margin = Inches(0.75)
        section.left_margin = Inches(0.8)
        section.right_margin = Inches(0.8)

    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)

    # Başlık Bloğu
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_t = p_title.add_run("Derin Öğrenme Uygulaması: Regresyon Probleminde Hiperparametre Analizi")
    r_t.bold = True
    r_t.font.size = Pt(15)
    r_t.font.color.rgb = RGBColor(15, 76, 129)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_s = p_sub.add_run(
        "Hazırlayan: Rabia Kayabaş | Öğrenci No: 363425002\n"
        "Marmara Üniversitesi TBMYO — Yapay Zeka Operatörlüğü | Tarih: 29.11.2026"
    )
    r_s.font.size = Pt(9.5)
    r_s.font.color.rgb = RGBColor(90, 100, 110)

    # Deney Düzeneği
    h0 = doc.add_heading("1. Deney Düzeneği ve Sabit Parametreler", level=1)
    h0.runs[0].font.color.rgb = RGBColor(15, 76, 129)

    maddeler = [
        "Hedef Fonksiyon ve Veri Seti: g(p) = 1 + sin(π·p / 4) fonksiyonu için [-2, 2] aralığında eşit aralıklı 81 eğitim noktası (tam yığın / full-batch) ve değerlendirme için 400 test noktası kullanılmıştır.",
        "Temel Ağ Mimarisi: 1 giriş nöronu, 10 nöronlu 1 gizli katman ve 1 lineer çıkış nöronundan oluşan 1-10-1 çok katmanlı algılayıcı (MLP) yapısı kurulmuştur.",
        "Kayıp Fonksiyonu ve Ölçütler: Eğitimde Yarım Ortalama Kare Hata L = ½(t - a)² minimize edilmiş, karşılaştırmalarda son kayıp, en düşük kayıp ve RMSE ölçütleri kullanılmıştır.",
        "Tekrarlanabilirlik (Seed): Tüm deney gruplarında başlangıç koşullarını sabitlemek amacıyla Random Seed = 2 ve 1000 Epoch uygulanmıştır."
    ]
    for m in maddeler:
        p = doc.add_paragraph(m, style="List Bullet")
        p.paragraph_format.space_after = Pt(3)

    # --------------------------------------------------------------------------
    # BÖLÜM 2: AKTİVASYON FONKSİYONLARI
    # --------------------------------------------------------------------------
    h1 = doc.add_heading("2. Aktivasyon Fonksiyonlarının Karşılaştırılması", level=1)
    h1.runs[0].font.color.rgb = RGBColor(15, 76, 129)

    sub1 = df[df["Kategori"] == "1_Aktivasyon"].reset_index(drop=True)
    best1 = int(sub1["RMSE"].idxmin())
    rows1 = []
    for idx, r in sub1.iterrows():
        ad = f"{r['Parametre']} (En İyi)" if idx == best1 else r["Parametre"]
        rows1.append([ad, f"{r['Son_Loss']:.6f}", f"{r['Min_Loss']:.6f}", f"{r['RMSE']:.6f}", f"{r['Sure_sn']:.2f}"])
    tablo_ekle(doc, ["Aktivasyon Fonksiyonu", "Son Loss (Yarım MSE)", "Min Loss", "RMSE", "Süre (sn)"], rows1, best1)

    p1 = doc.add_paragraph(
        "Değerlendirme: Seed = 2 koşulunda en düşük RMSE (0.013813) ve son kayıp (0.000095) değerini PReLU aktivasyon fonksiyonu sağlamıştır. "
        "PReLU, negatif giriş bölgesindeki eğim katsayısını eğitim sırasında uyarlanabilir biçimde öğrenebildiği için sinüzoidal eğrinin büküm noktalarına çok hassas uyum sağlamıştır. "
        "PReLU'yu çok yakın değerlerle Sigmoid (RMSE: 0.014486) ve Tanh (RMSE: 0.014764) takip ederken; SiLU (RMSE: 0.073129) 1000 epoch sonunda en yüksek hatada kalmıştır."
    )
    p1.paragraph_format.space_after = Pt(6)

    en_iyi_akt_klasor = os.path.join(CIKTI_KLASORU, "1_Aktivasyon_prelu")
    gorsel_ekle(doc, os.path.join(en_iyi_akt_klasor, "epoch_adimlari.png"), "Şekil 1. En başarılı aktivasyon fonksiyonu (PReLU) için seçili epoch adımlarında hedef ve model tahmini.")
    gorsel_ekle(doc, os.path.join(en_iyi_akt_klasor, "egri_uyumu.png"), "Şekil 2. PReLU aktivasyon fonksiyonunda 1000 epoch boyunca tahmin eğrisinin yakınsama süreci.", genislik_inch=5.4)
    gorsel_ekle(doc, os.path.join(en_iyi_akt_klasor, "kayip_grafigi.png"), "Şekil 3. PReLU aktivasyon fonksiyonu için doğrusal ve logaritmik kayıp (Yarım MSE) eğrileri.")

    # --------------------------------------------------------------------------
    # BÖLÜM 3: ÖĞRENME ORANLARI
    # --------------------------------------------------------------------------
    h2 = doc.add_heading("3. Öğrenme Oranlarının (Learning Rate) Karşılaştırılması", level=1)
    h2.runs[0].font.color.rgb = RGBColor(15, 76, 129)

    sub2 = df[df["Kategori"] == "2_OgrenmeOrani"].reset_index(drop=True)
    best2 = int(sub2["RMSE"].idxmin())
    rows2 = []
    for idx, r in sub2.iterrows():
        ad = f"{r['Ogrenme_Orani']} (En İyi)" if idx == best2 else f"{r['Ogrenme_Orani']}"
        rows2.append([ad, f"{r['Son_Loss']:.6f}", f"{r['Min_Loss']:.6f}", f"{r['RMSE']:.6f}", f"{r['Sure_sn']:.2f}"])
    tablo_ekle(doc, ["Öğrenme Oranı (LR)", "Son Loss (Yarım MSE)", "Min Loss", "RMSE", "Süre (sn)"], rows2, best2)

    p2 = doc.add_paragraph(
        "Değerlendirme: ReLU gizli katman ve Adam optimizasyonu ile yapılan karşılaştırmada en dengeli ve düşük hata oranı LR = 0.01 (RMSE: 0.039701) ile elde edilmiştir. "
        "LR = 0.001 seçildiğinde adım boyutu küçük kaldığı için 1000 epoch sonunda yakınsama tamamlanamamış (RMSE: 0.062466); "
        "LR = 0.1 seçildiğinde ise büyük güncelleme adımları erken dönemde bazı ReLU birimlerini etkisiz (ölü) hale getirmiş olabileceği için hatanın 0.072379 seviyesinde sabitlenmesine yol açmıştır."
    )
    p2.paragraph_format.space_after = Pt(6)

    en_iyi_lr_klasor = os.path.join(CIKTI_KLASORU, "2_OgrenmeOrani_lr_0.01")
    gorsel_ekle(doc, os.path.join(en_iyi_lr_klasor, "epoch_adimlari.png"), "Şekil 4. En iyi öğrenme oranı (LR = 0.01) için seçili epoch'larda fonksiyon yaklaşımı.")
    gorsel_ekle(doc, os.path.join(en_iyi_lr_klasor, "kayip_grafigi.png"), "Şekil 5. LR = 0.01 için doğrusal ve logaritmik kayıp eğrileri.")

    # --------------------------------------------------------------------------
    # BÖLÜM 4: OPTİMİZASYON ALGORİTMALARI
    # --------------------------------------------------------------------------
    h3 = doc.add_heading("4. Optimizasyon Algoritmalarının Karşılaştırılması", level=1)
    h3.runs[0].font.color.rgb = RGBColor(15, 76, 129)

    sub3 = df[df["Kategori"] == "3_Optimizer"].reset_index(drop=True)
    best3 = int(sub3["RMSE"].idxmin())
    rows3 = []
    for idx, r in sub3.iterrows():
        ad = f"{r['Optimizer']} (En İyi)" if idx == best3 else r["Optimizer"]
        rows3.append([ad, f"{r['Son_Loss']:.6f}", f"{r['Min_Loss']:.6f}", f"{r['RMSE']:.6f}", f"{r['Sure_sn']:.2f}"])
    tablo_ekle(doc, ["Optimizasyon Algoritması", "Son Loss (Yarım MSE)", "Min Loss", "RMSE", "Süre (sn)"], rows3, best3)

    p3 = doc.add_paragraph(
        "Değerlendirme: Adaptif moment kestirimi kullanan Adam algoritması (RMSE: 0.039701) en başarılı sonucu üretmiştir. "
        "RMSprop algoritması da Adam'a oldukça yakın bir performans sergilemiş (RMSE: 0.040389), ancak 1000. epoch civarında hafif salınım göstererek minimum kaybı olan 0.000804'ün biraz üzerinde (0.000816) tamamlamıştır. "
        "Sabit öğrenme adımlı klasik SGD ise tam yığın eğitimde 1000 epoch içerisinde yeterince hızlı ilerleyememiştir (RMSE: 0.171347)."
    )
    p3.paragraph_format.space_after = Pt(6)

    en_iyi_opt_klasor = os.path.join(CIKTI_KLASORU, "3_Optimizer_adam")
    gorsel_ekle(doc, os.path.join(en_iyi_opt_klasor, "egri_uyumu.png"), "Şekil 6. Adam optimizasyon algoritması ile ağ çıkışının epoch'lar boyunca değişimi.", genislik_inch=5.4)
    gorsel_ekle(doc, os.path.join(en_iyi_opt_klasor, "kayip_grafigi.png"), "Şekil 7. Adam optimizasyonu için kayıp grafiği.")

    # --------------------------------------------------------------------------
    # BÖLÜM 5: BAŞLANGIÇ AĞIRLIK DAĞILIMLARI
    # --------------------------------------------------------------------------
    h4 = doc.add_heading("5. Başlangıç Ağırlık Dağılımlarının Karşılaştırılması", level=1)
    h4.runs[0].font.color.rgb = RGBColor(15, 76, 129)

    sub4 = df[df["Kategori"] == "4_Baslangic"].reset_index(drop=True)
    best4 = int(sub4["RMSE"].idxmin())
    rows4 = []
    for idx, r in sub4.iterrows():
        ad = f"{r['Parametre'].capitalize()} (En İyi)" if idx == best4 else r["Parametre"].capitalize()
        rows4.append([ad, f"{r['Son_Loss']:.6f}", f"{r['Min_Loss']:.6f}", f"{r['RMSE']:.6f}", f"{r['Sure_sn']:.2f}"])
    tablo_ekle(doc, ["Başlangıç Dağılımı", "Son Loss (Yarım MSE)", "Min Loss", "RMSE", "Süre (sn)"], rows4, best4)

    p4 = doc.add_paragraph(
        "Değerlendirme: Ortalaması 0, standart sapması 0.2 olan Normal dağılım (RMSE: 0.039701), [-0.2, 0.2] aralığındaki Uniform dağılıma (RMSE: 0.072331) kıyasla yaklaşık %45 daha düşük hata vermiştir. "
        "Normal dağılım ağırlıkları sıfır merkezli daha yumuşak bir yayılımla başlattığı için gizli katmandaki ReLU nöronları daha dengeli kırılma noktaları oluşturmuştur."
    )
    p4.paragraph_format.space_after = Pt(6)

    en_iyi_init_klasor = os.path.join(CIKTI_KLASORU, "4_Baslangic_normal")
    gorsel_ekle(doc, os.path.join(en_iyi_init_klasor, "epoch_adimlari.png"), "Şekil 8. Normal başlangıç dağılımı için seçili epoch adımlarında eğri uyumu.")

    # --------------------------------------------------------------------------
    # BÖLÜM 6: GENEL ÖZET GRAFİK VE SONUÇ
    # --------------------------------------------------------------------------
    h5 = doc.add_heading("6. Genel Değerlendirme ve Sonuç", level=1)
    h5.runs[0].font.color.rgb = RGBColor(15, 76, 129)

    gorsel_ekle(doc, os.path.join(CIKTI_KLASORU, "ozet_rmse_grafigi.png"), "Şekil 9. Dört hiperparametre grubuna ait 1000 epoch sonu RMSE değerlerinin karşılaştırmalı özeti (yeşil sütun: grup birincisi).", genislik_inch=6.4)

    p5 = doc.add_paragraph(
        "Seed = 2 ve 1000 epoch üzerinden yürütülen tüm deneyler sonucunda, g(p) = 1 + sin(π·p / 4) regresyon probleminde ağ başarımını belirleyen en kritik etkenin gizli katman aktivasyon fonksiyonu seçimi olduğu görülmüştür. "
        "Öğrenilebilir negatif eğime sahip PReLU ve pürüzsüz türevli Sigmoid/Tanh fonksiyonları parçalı doğrusal ReLU ailesine göre çok daha yüksek doğruluk sunmuştur. "
        "Ayrıca orta düzey bir öğrenme oranı (0.01), adaptif optimizasyon (Adam) ve Normal ağırlık başlatmasının birlikte kullanılması en kararlı yakınsamayı sağlamıştır."
    )

    doc.save(CIKTI_DOCX)
    print(f"Başarıyla oluşturuldu: {CIKTI_DOCX}")


if __name__ == "__main__":
    rapor_olustur()
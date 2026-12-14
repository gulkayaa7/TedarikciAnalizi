# TEDARİKÇİ SEÇİMİ İÇİN KARAR DESTEK SİSTEMİ

## Proje Hakkında

Bu proje, Yazılım Mühendisliği lisans bitirme projesi kapsamında geliştirilmektedir.

Projenin amacı, işletmelerin satın alma süreçlerinde karşılaştıkları tedarikçi seçimi problemini veri odaklı yaklaşımlarla ele alan bir karar destek sistemi geliştirmektir.

Proje kapsamında makine öğrenmesi, TOPSIS ve büyük dil modeli tabanlı değerlendirme yaklaşımları karşılaştırılmaktadır.

## Değerlendirme Kriterleri

- Maliyet
- Kalite
- Teslimat süresi
- Risk
- ESG (Çevresel, Sosyal ve Yönetişim)

## Kullanılan Yöntemler

### Makine Öğrenmesi

- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine (SVM)
- XGBoost
- CatBoost

### Çok Kriterli Karar Verme

- Equal-TOPSIS
- AHP-TOPSIS
- Entropy-TOPSIS
- CRITIC-TOPSIS

### Büyük Dil Modeli

Gemini 3.5 Flash Lite modeli, Gemini API entegrasyonu ile kullanılmaktadır.

- Ağırlıksız değerlendirme
- AHP ağırlıklı değerlendirme
- Tekrarlı deneyler ve karar istikrarı analizi

## Kullanılan Teknolojiler

- Python 3.11.7
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- CatBoost
- Google GenAI SDK
- Visual Studio Code

## Proje Dosya Yapısı

```text
TedarikciAnalizi/
├── data/
├── results/
│   └── gemini/
├── 01_veri_kesfi.ipynb
├── gemini_baglanti_testi.py
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Kurulum

Python 3.11.7 kullanılması önerilmektedir.

Gerekli Python kütüphanelerini yüklemek için:

```bash
python -m pip install -r requirements.txt
```

Ana analiz dosyası:

```text
01_veri_kesfi.ipynb
```

Gemini API işlemleri için geçerli bir API anahtarı gerekmektedir. API anahtarları güvenlik nedeniyle proje deposunda saklanmamaktadır.

Daha önce gerçekleştirilen Gemini deneylerinin kayıtları results/gemini klasöründe bulunmaktadır. Mevcut deney sonuçlarını incelemek için API isteklerinin yeniden gerçekleştirilmesi gerekmemektedir.

## Performans Değerlendirmesi

Yöntemler 31 satın alma talebi ve 86 tedarikçi alternatifinden oluşan ortak test veri seti üzerinde karşılaştırılmıştır.

Temel karşılaştırma metrikleri:

- Request Accuracy
- Mean Reciprocal Rank (MRR)

Ayrıca yöntemler arası karar uyumu, kriter ağırlıklandırmanın etkisi ve Gemini'nin karar istikrarı incelenmiştir.

Performans sonuçları mutlak tedarikçi seçimi doğruluğunu değil, tarihsel tedarikçi seçimleriyle uyumu ifade etmektedir.


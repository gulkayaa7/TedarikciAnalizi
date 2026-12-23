# TEDARİKÇİ SEÇİMİ İÇİN KARAR DESTEK SİSTEMİ

## Proje Hakkında

Bu proje, Yazılım Mühendisliği lisans bitirme projesi kapsamında geliştirilmiştir.

Projenin amacı, işletmelerin satın alma süreçlerinde karşılaştıkları tedarikçi seçimi problemini veri odaklı yaklaşımlarla ele alan bir karar destek sistemi geliştirmektir.

Proje kapsamında makine öğrenmesi, TOPSIS ve büyük dil modeli tabanlı değerlendirme yaklaşımları karşılaştırılmıştır. Geliştirilen Streamlit tabanlı uygulama aracılığıyla tedarikçi alternatifleri değerlendirilebilmekte ve deneysel performans sonuçları incelenebilmektedir.

## Veri Seti

Projede ChainIQ START Hack 2026 satın alma veri setinin IT kategorisine ait kayıtlar kullanılmıştır.

Veri kaynağı: https://github.com/pvinnbru/ChainIQ-START-Hack-2026

## Değerlendirme Kriterleri

- Birim maliyet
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

Gemini 3.5 Flash Lite modeli, Gemini API entegrasyonu ile kullanılmıştır.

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
- Streamlit
- Joblib
- SciPy
- Visual Studio Code

## Proje Dosya Yapısı

```text
TedarikciAnalizi/
├── data/
├── artifacts/
│   ├── ml_models.joblib
│   ├── decision_config.json
│   └── comparison_performance.csv
├── decision_support/
├── results/
│   └── gemini/
├── tests/
│   └── fixtures/
│       └── common_test_reference.csv
├── 01_veri_kesfi.ipynb
├── app.py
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

Ana analiz dosyası: `01_veri_kesfi.ipynb`

## Uygulamanın Çalıştırılması

Proje klasöründen aşağıdaki komut çalıştırılarak karar destek sistemi başlatılabilir:

```bash
streamlit run app.py
```

Gemini değerlendirmelerinin kullanılabilmesi için geçerli bir API anahtarı gerekmektedir. API anahtarı, yerel `.streamlit/secrets.toml` dosyasında aşağıdaki biçimde tanımlanmalıdır:

```toml
GEMINI_API_KEY = "BURAYA_API_ANAHTARIN"
```

API anahtarları güvenlik nedeniyle proje deposunda saklanmamaktadır. Makine öğrenmesi ve TOPSIS yöntemleri API anahtarı olmadan kullanılabilmektedir.

Daha önce gerçekleştirilen Gemini deneylerinin kayıtları `results/gemini/` klasöründe bulunmaktadır. Mevcut deney sonuçlarını incelemek için API isteklerinin yeniden gerçekleştirilmesi gerekmemektedir.

## Yazılım Doğrulama Testleri

Makine öğrenmesi ve TOPSIS yöntemlerinin doğrulama testleri aşağıdaki komutlarla çalıştırılabilir:

```bash
python -m decision_support.ml
python -m decision_support.topsis
```

## Performans Değerlendirmesi

Yöntemler 31 satın alma talebi ve 86 tedarikçi alternatifinden oluşan ortak test veri seti üzerinde karşılaştırılmıştır.

Temel karşılaştırma metrikleri:

- Request Accuracy
- Mean Reciprocal Rank (MRR)

Ayrıca yöntemler arası karar uyumu, kriter ağırlıklandırmanın etkisi ve Gemini'nin karar istikrarı incelenmiştir.

Performans sonuçları mutlak tedarikçi seçimi doğruluğunu değil, tarihsel tedarikçi seçimleriyle uyumu ifade etmektedir.
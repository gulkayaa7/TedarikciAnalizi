from google import genai
from google.genai import types
from getpass import getpass
import json

# API anahtarını güvenli şekilde al
api_key = getpass("Gemini API anahtarınızı girin: ")

# Gemini istemcisini oluştur
client = genai.Client(api_key=api_key)

# Kullanılacak model
model_name = "gemini-3.5-flash-lite"

# Örnek değerlendirme istemi
prompt = """
Bir tedarikçi seçimi karar destek sistemi olarak çalış.

Aşağıdaki üç tedarikçiyi beş kriter açısından değerlendir.

Kriterlerin tercih yönleri:
- Birim maliyet: düşük olması tercih edilir.
- Kalite: yüksek olması tercih edilir.
- Teslimat süresi: düşük olması tercih edilir.
- Risk: düşük olması tercih edilir.
- ESG: yüksek olması tercih edilir.

Tedarikçi A:
Birim maliyet: 120
Kalite: 90
Teslimat süresi: 5
Risk: 12
ESG: 75

Tedarikçi B:
Birim maliyet: 110
Kalite: 80
Teslimat süresi: 8
Risk: 25
ESG: 70

Tedarikçi C:
Birim maliyet: 135
Kalite: 95
Teslimat süresi: 6
Risk: 15
ESG: 85

Kriterlere dışarıdan belirlenmiş ağırlık verilmemiştir.
Yalnızca verilen bilgileri kullan.

Tüm tedarikçileri en uygun olandan en az uygun
olana doğru sırala.

Yanıtını aşağıdaki JSON yapısında ver:

{
    "ranking": ["A", "B", "C"],
    "selected_supplier": "A",
    "reason": "Seçimin gerekçesi"
}

Yukarıdaki JSON yalnızca çıktı biçimi örneğidir.
Sıralamayı kendi değerlendirmene göre oluştur.
"""

# Gemini API isteği
response = client.models.generate_content(
    model=model_name,
    contents=prompt,
    config=types.GenerateContentConfig(
        response_mime_type="application/json"
    )
)

# JSON yanıtını Python sözlüğüne dönüştür
result = json.loads(response.text)

# Sonuçları göster
print("\nKullanılan model:", model_name)

print("\nDeğerlendirme sonucu:")
print(json.dumps(result, indent=4, ensure_ascii=False))

# Çıktının doğrulanması
assert sorted(result["ranking"]) == ["A", "B", "C"]

assert result["selected_supplier"] == result["ranking"][0]

assert isinstance(result["reason"], str)
assert result["reason"].strip()

print("\nÇıktı kontrolleri başarılı.")
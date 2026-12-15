import json
import time

import pandas as pd

from google import genai
from google.genai import types

from .gemini import (
    prepare_gemini_alternatives,
    build_gemini_prompt,
    validate_gemini_response
)


def create_gemini_client(api_key):

    # API anahtarı kontrolü
    if not isinstance(api_key, str) or not api_key.strip():

        raise ValueError(
            "Gemini API anahtarı girilmelidir."
        )

    # Otomatik yeniden denemeyi kapat
    http_options = types.HttpOptions(
        retry_options=types.HttpRetryOptions(
            attempts=1
        )
    )

    # Gemini istemcisini oluştur
    return genai.Client(
        api_key=api_key.strip(),
        http_options=http_options
    )


def build_generation_config(config):

    gemini_config = config["gemini"]

    # Notebook'taki JSON yanıt şeması
    schema = types.Schema(

        type=types.Type.OBJECT,

        properties={

            "ranking": types.Schema(
                type=types.Type.ARRAY,
                items=types.Schema(
                    type=types.Type.STRING
                )
            ),

            "selected_supplier": types.Schema(
                type=types.Type.STRING
            ),

            "reason": types.Schema(
                type=types.Type.STRING
            )
        },

        required=[
            "ranking",
            "selected_supplier",
            "reason"
        ]
    )

    # Önceki deneylerdeki model parametreleri
    return types.GenerateContentConfig(
        temperature=gemini_config["temperature"],
        response_mime_type=gemini_config["response_mime_type"],
        candidate_count=gemini_config["candidate_count"],
        response_schema=schema
    )


def evaluate_gemini(alternatives, config, scenario, client):

    # Tedarikçilerin anonimleştirilmesi
    prepared = prepare_gemini_alternatives(
        alternatives
    )

    # Değerlendirme isteminin oluşturulması
    prompt = build_gemini_prompt(
        prepared,
        config,
        scenario
    )

    expected_codes = prepared["anonymous_id"].tolist()

    # Anonim kodların gerçek kimliklerle eşleştirilmesi
    mapping = dict(zip(
        prepared["anonymous_id"],
        prepared["supplier_id"]
    ))

    generation_config = build_generation_config(config)

    # Sonuç kayıt yapısı
    result = {
        "scenario": scenario,
        "model": config["gemini"]["model"],
        "model_version": None,
        "status": None,
        "ranking": None,
        "selected_supplier": None,
        "reason": None,
        "anonymous_mapping": mapping,
        "error": None,
        "error_code": None,
        "response_time_seconds": None
    }

    start = time.perf_counter()

    # Gemini API isteği
    try:

        response = client.models.generate_content(
            model=result["model"],
            contents=prompt,
            config=generation_config
        )

    except Exception as error:

        result["status"] = "API_Error"

        code = getattr(error, "code", None)

        if isinstance(code, int):

            result["error_code"] = code

        # Gizli bilgi içerebilecek ham hata ayrıntısını gösterme
        result["error"] = (
            f"Gemini API isteği başarısız: "
            f"{type(error).__name__}."
        )

        result["response_time_seconds"] = (
            time.perf_counter() - start
        )

        return result

    # Model yanıtının doğrulanması
    try:

        result["model_version"] = getattr(
            response,
            "model_version",
            None
        )

        parsed = validate_gemini_response(
            response.text,
            expected_codes
        )

        # Anonim sıralamanın gerçek kimliklere dönüştürülmesi
        result["ranking"] = pd.DataFrame([

            {
                "supplier_id": mapping[code],
                "anonymous_id": code,
                "Rank": rank
            }

            for rank, code in enumerate(
                parsed["ranking"],
                start=1
            )
        ])

        result["selected_supplier"] = mapping[
            parsed["selected_supplier"]
        ]

        result["reason"] = parsed["reason"]

        result["status"] = "Success"

    except Exception as error:

        result["status"] = "Invalid_Response"

        result["ranking"] = None

        result["selected_supplier"] = None

        result["reason"] = None

        result["error"] = (
            f"Gemini yanıtı doğrulanamadı: "
            f"{type(error).__name__}."
        )

    result["response_time_seconds"] = (
        time.perf_counter() - start
    )

    return result


# Bağımsız Gemini API modülü testleri
if __name__ == "__main__":

    from types import SimpleNamespace

    from .resources import load_resources

    config = load_resources()["config"]

    # Temsili tedarikçi alternatifleri
    example = pd.DataFrame({

        "supplier_id": [
            "SUP-TEST-01",
            "SUP-TEST-02",
            "SUP-TEST-03"
        ],

        "unit_cost": [1200, 1150, 1300],

        "quality_score": [90, 85, 93],

        "lead_time_days": [20, 25, 18],

        "risk_score": [15, 20, 12],

        "esg_score": [80, 75, 82]
    })

    # Temsili model yanıtı
    mock_response = {
        "ranking": ["A", "C", "B"],
        "selected_supplier": "A",
        "reason": "Kriterler birlikte değerlendirildi."
    }

    # Gerçek API çağrısı yapmayan test sınıfı
    class MockModels:

        def __init__(
            self,
            response_data=None,
            error=None
        ):

            self.response_data = response_data
            self.error = error
            self.calls = []

        def generate_content(self, **kwargs):

            self.calls.append(kwargs)

            if self.error is not None:

                raise self.error

            return SimpleNamespace(

                text=json.dumps(
                    self.response_data,
                    ensure_ascii=False
                ),

                model_version="mock"
            )

    # Beklenen tedarikçi eşleşmeleri
    prepared = prepare_gemini_alternatives(example)

    expected_mapping = dict(zip(
        prepared["anonymous_id"],
        prepared["supplier_id"]
    ))

    # İki senaryonun yapılandırma ve eşleştirme testi
    for scenario in config["gemini"]["scenarios"]:

        mock_models = MockModels(mock_response)

        client = SimpleNamespace(
            models=mock_models
        )

        result = evaluate_gemini(
            example,
            config,
            scenario,
            client
        )

        assert result["status"] == "Success"

        assert (
            result["selected_supplier"]
            == expected_mapping["A"]
        )

        assert result["ranking"]["supplier_id"].tolist() == [

            expected_mapping[code]

            for code in ["A", "C", "B"]
        ]

        # Her değerlendirme için tek istek
        assert len(mock_models.calls) == 1

        call = mock_models.calls[0]

        # API modelinin kontrolü
        assert (
            call["model"]
            == config["gemini"]["model"]
        )

        # İstem içeriğinin kontrolü
        assert call["contents"] == build_gemini_prompt(
            prepared,
            config,
            scenario
        )

        # Model parametrelerinin kontrolü
        assert (
            call["config"].temperature
            == config["gemini"]["temperature"]
        )

        assert (
            call["config"].candidate_count
            == config["gemini"]["candidate_count"]
        )

        assert (
            call["config"].response_mime_type
            == config["gemini"]["response_mime_type"]
        )

        # Gerçek tedarikçi kimliklerinin gönderilmediğini doğrula
        for supplier_id in example["supplier_id"]:

            assert supplier_id not in call["contents"]

        print(
            f"{scenario}: API yapılandırması "
            "ve kimlik eşleştirme başarılı."
        )

    # Geçersiz model yanıtı testi
    invalid_data = {
        **mock_response,
        "ranking": ["A", "A", "C"]
    }

    invalid_client = SimpleNamespace(
        models=MockModels(invalid_data)
    )

    invalid_result = evaluate_gemini(
        example,
        config,
        "Unweighted",
        invalid_client
    )

    assert invalid_result["status"] == "Invalid_Response"

    assert invalid_result["ranking"] is None

    print(
        "Geçersiz yanıt yönetimi: Başarılı"
    )

    # API hata yönetimi testi
    error_client = SimpleNamespace(
        models=MockModels(
            error=RuntimeError("Test hatası")
        )
    )

    error_result = evaluate_gemini(
        example,
        config,
        "Unweighted",
        error_client
    )

    assert error_result["status"] == "API_Error"

    assert error_result["ranking"] is None

    assert len(error_client.models.calls) == 1

    print(
        "API hata yönetimi: Başarılı"
    )

    print(
        "Tüm Gemini API modülü testleri başarılı."
    )

    print(
        "Gerçek API isteği gönderilmedi."
    )
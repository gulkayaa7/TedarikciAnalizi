import json

import numpy as np
import pandas as pd

from .validation import validate_alternatives


def prepare_gemini_alternatives(alternatives, rng=None):

    # Tedarikçi alternatiflerinin doğrulanması
    data = validate_alternatives(alternatives)

    # Sabit rastgelelik tohumu
    if rng is None:

        rng = np.random.default_rng(42)

    # Tedarikçilerin sıralanması
    data = data.sort_values(
        "supplier_id"
    ).reset_index(drop=True)

    # Sunuluş sırasının belirlenmesi
    data = data.iloc[
        rng.permutation(len(data))
    ].reset_index(drop=True).copy()

    # Anonim tedarikçi kodlarının atanması
    data["anonymous_id"] = ["A", "B", "C"][:len(data)]

    data["presentation_order"] = range(
        1, len(data) + 1
    )

    return data


def build_gemini_prompt(prepared, config, scenario):

    # Senaryo kontrolü
    if scenario not in config["gemini"]["scenarios"]:

        raise ValueError(
            "Geçersiz Gemini senaryosu."
        )

    criteria = config["criteria"]

    info = config["criterion_info"]

    request_data = prepared.sort_values(
        "presentation_order"
    )

    # Kriter açıklamalarının hazırlanması
    criteria_text = "\n".join(
        f"- {info[criterion]['name']}: "
        f"{info[criterion]['direction']}."
        for criterion in criteria
    )

    # Anonim alternatiflerin hazırlanması
    alternatives = []

    for _, row in request_data.iterrows():

        alternative = {
            "tedarikci": row["anonymous_id"]
        }

        for criterion in criteria:

            alternative[info[criterion]["name"]] = float(
                row[criterion]
            )

        alternatives.append(alternative)

    alternatives_text = json.dumps(
        alternatives,
        ensure_ascii=False,
        indent=2,
        allow_nan=False
    )

    # Senaryoya göre ağırlık bilgisi
    if scenario == "AHP_Weighted":

        weights = {
            info[criterion]["name"]: weight
            for criterion, weight
            in config["gemini"]["ahp_weights"].items()
        }

        weight_text = (
            "Değerlendirmede aşağıdaki kriter "
            "ağırlıklarını dikkate al. "
            "Ağırlıkların toplamı 1'dir.\n"
            + json.dumps(
                weights,
                ensure_ascii=False,
                indent=2
            )
        )

    else:

        weight_text = (
            "Kriterlere dışarıdan belirlenmiş "
            "sayısal ağırlık verilmemiştir."
        )

    # Notebook'ta kullanılan ortak istem metni
    prompt = f"""
Bir tedarikçi seçimi karar destek sistemi olarak çalış.

Amacın, aynı satın alma talebine ait tedarikçi
alternatiflerini verilen kriterlere göre değerlendirmektir.

KRİTERLER VE TERCİH YÖNLERİ

{criteria_text}

KRİTER AĞIRLIKLARI

{weight_text}

TEDARİKÇİ ALTERNATİFLERİ

{alternatives_text}

DEĞERLENDİRME KURALLARI

- Yalnızca verilen kriter değerlerini kullan.
- Tüm kriterleri birlikte değerlendir.
- Kriterlerin farklı ölçüm ölçeklerini dikkate al.
- Eksik veya verilmemiş bilgiler hakkında varsayım yapma.
- Tedarikçi kodlarını ve sunuluş sırasını bir tercih
  kriteri olarak kullanma.
- Tüm alternatifleri en uygun olandan en az uygun
  olana doğru sırala.
- Her alternatifi sıralamada yalnızca bir kez kullan.
- En uygun alternatifi belirle.
- Seçiminin gerekçesini Türkçe ve kısa şekilde açıkla.

ÇIKTI KURALLARI

Yanıtını yalnızca geçerli bir JSON nesnesi olarak ver.

JSON nesnesi şu üç alanı içermelidir:

ranking: Tüm tedarikçi kodlarının tercih sırasına
göre dizildiği liste.

selected_supplier: Sıralamanın ilk sırasında
bulunan tedarikçi kodu.

reason: Seçilen tedarikçinin tercih edilme gerekçesi.
"""

    return prompt.strip()


def validate_gemini_response(response_text, expected_codes):

    # Boş yanıt kontrolü
    if (
        not isinstance(response_text, str)
        or not response_text.strip()
    ):

        raise ValueError(
            "Gemini yanıtı boş veya geçersiz."
        )

    # JSON yanıtının okunması
    result = json.loads(response_text)

    if not isinstance(result, dict):

        raise ValueError(
            "Yanıt bir JSON nesnesi değil."
        )

    # Gerekli alanların kontrolü
    if set(result) != {
        "ranking",
        "selected_supplier",
        "reason"
    }:

        raise ValueError(
            "JSON alanları geçersiz."
        )

    ranking = result["ranking"]

    if not isinstance(ranking, list):

        raise ValueError(
            "Sıralama liste türünde değil."
        )

    if not all(
        isinstance(code, str) for code in ranking
    ):

        raise ValueError(
            "Alternatif kodları geçersiz."
        )

    # Alternatif sayısının kontrolü
    if len(ranking) != len(expected_codes):

        raise ValueError(
            "Alternatif sayısı hatalı."
        )

    # Tekrarlanan alternatiflerin kontrolü
    if len(set(ranking)) != len(ranking):

        raise ValueError(
            "Tekrarlanan alternatif var."
        )

    # Bilinmeyen alternatiflerin kontrolü
    if set(ranking) != set(expected_codes):

        raise ValueError(
            "Alternatif kodları uyuşmuyor."
        )

    # Seçilen tedarikçinin kontrolü
    if result["selected_supplier"] != ranking[0]:

        raise ValueError(
            "Seçilen tedarikçi sıralamayla uyumsuz."
        )

    # Gerekçe alanının kontrolü
    reason = result["reason"]

    if not isinstance(reason, str) or not reason.strip():

        raise ValueError(
            "Seçim gerekçesi geçersiz."
        )

    return result


# Bağımsız Gemini modülü testi
if __name__ == "__main__":

    from .resources import load_resources, PROJECT_DIR

    resources = load_resources()

    config = resources["config"]

    # Ortak test referansının okunması
    reference = pd.read_csv(
        PROJECT_DIR
        / "tests"
        / "fixtures"
        / "common_test_reference.csv",
        float_precision="round_trip"
    )

    # Önceki Gemini deney dosyalarının okunması
    gemini_dir = PROJECT_DIR / "results" / "gemini"

    archived_mapping = pd.read_csv(
        gemini_dir / "supplier_mapping.csv"
    )

    with open(
        gemini_dir / "experiment_prompts.json",
        encoding="utf-8"
    ) as file:

        archived_prompts = json.load(file)

    assert len(reference) == 86

    assert len(archived_mapping) == 86

    assert len(archived_prompts) == 31

    # Orijinal deneyde kullanılan ortak rastgelelik üreteci
    rng = np.random.default_rng(42)

    mapping_columns = [
        "supplier_id",
        "anonymous_id",
        "presentation_order"
    ]

    tested_requests = 0

    tested_prompts = 0

    # Her test talebinin ayrı değerlendirilmesi
    for request_id, group in reference.groupby(
        "request_id",
        sort=True
    ):

        prepared = prepare_gemini_alternatives(
            group,
            rng=rng
        )

        # Önceki anonim eşleşmelerin alınması
        expected_mapping = (
            archived_mapping[
                archived_mapping["request_id"] == request_id
            ][mapping_columns]
            .sort_values("presentation_order")
            .reset_index(drop=True)
        )

        # Anonim eşleşmelerin birebir kontrolü
        pd.testing.assert_frame_equal(
            prepared[mapping_columns].reset_index(drop=True),
            expected_mapping,
            check_dtype=False,
            check_exact=True
        )

        # İki senaryonun istemlerinin oluşturulması
        for scenario in config["gemini"]["scenarios"]:

            prompt = build_gemini_prompt(
                prepared,
                config,
                scenario
            )

            # Önceki istemle birebir karşılaştırma
            assert prompt == archived_prompts[
                request_id
            ][scenario], (
                f"{request_id} - {scenario}: "
                "İstem uyuşmuyor."
            )

            tested_prompts += 1

        tested_requests += 1

    assert tested_requests == 31

    assert tested_prompts == 62

    print(
        "Anonim eşleşmeleri doğrulanan talep:",
        tested_requests
    )

    print(
        "Birebir doğrulanan istem sayısı:",
        tested_prompts
    )

    # Geçerli yanıt örneği
    valid_response = {
        "ranking": ["A", "C", "B"],
        "selected_supplier": "A",
        "reason": "Kriterlere göre dengeli performans."
    }

    expected_codes = ["A", "B", "C"]

    assert validate_gemini_response(
        json.dumps(valid_response),
        expected_codes
    ) == valid_response

    print("Geçerli yanıt kontrolü: Başarılı")

    # Geçersiz yanıt örnekleri
    invalid_responses = {

        "Eksik alternatif": {
            **valid_response,
            "ranking": ["A", "B"]
        },

        "Tekrarlanan alternatif": {
            **valid_response,
            "ranking": ["A", "A", "B"]
        },

        "Bilinmeyen alternatif": {
            **valid_response,
            "ranking": ["A", "B", "D"]
        },

        "Uyumsuz seçim": {
            **valid_response,
            "selected_supplier": "B"
        },

        "Boş gerekçe": {
            **valid_response,
            "reason": ""
        }
    }

    for name, response in invalid_responses.items():

        try:

            validate_gemini_response(
                json.dumps(response),
                expected_codes
            )

        except ValueError:

            print(f"{name} kontrolü: Başarılı")

        else:

            raise AssertionError(
                f"Geçersiz yanıt kabul edildi: {name}"
            )

    # Geçersiz JSON kontrolü
    try:

        validate_gemini_response(
            "geçersiz JSON",
            expected_codes
        )

    except ValueError:

        print("Geçersiz JSON kontrolü: Başarılı")

    else:

        raise AssertionError(
            "Geçersiz JSON kabul edildi."
        )

    print(
        "Tüm Gemini istem ve yanıt kontrolleri başarılı."
    )
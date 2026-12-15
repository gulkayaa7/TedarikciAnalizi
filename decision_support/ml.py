import numpy as np
import pandas as pd

from .validation import validate_alternatives


def evaluate_ml(alternatives, models, features):

    # Satın alma talebinin alternatiflerini doğrula
    data = validate_alternatives(alternatives)

    if not models:

        raise ValueError(
            "En az bir ML modeli seçilmelidir."
        )

    # Notebook'taki logaritmik göreli maliyet dönüşümü
    with np.errstate(
        over="ignore",
        divide="ignore",
        invalid="ignore"
    ):

        relative_cost = (
            data["unit_cost"] / data["unit_cost"].min()
        )

        data["log_relative_cost"] = np.log(
            relative_cost
        )

    # ML girdi tablosunun hazırlanması
    X = data[list(features)].copy()

    if not np.isfinite(X.to_numpy()).all():

        raise ValueError(
            "ML girdilerinde geçersiz sayısal değer oluştu."
        )

    # Model sonuçlarının saklanması
    results = {}

    for model_name, model in models.items():

        # Pozitif sınıfın sütununu belirle (awarded = 1)
        positive_index = list(model.classes_).index(1)

        # Seçim skorlarını hesapla
        scores = model.predict_proba(X)[:, positive_index]

        # Skorların geçerliliğini kontrol et
        if (
            not np.isfinite(scores).all()
            or (scores < 0).any()
            or (scores > 1).any()
        ):

            raise ValueError(
                f"{model_name}: Geçersiz seçim skoru."
            )

        # Sonuç tablosunu oluştur
        ranked = data[["supplier_id"]].copy()

        ranked["Selection_Score"] = scores

        # Notebook'taki sıralama ve eşitlik çözümleme kuralı
        ranked = ranked.sort_values(
            ["Selection_Score", "supplier_id"],
            ascending=[False, True]
        ).reset_index(drop=True)

        # Tedarikçi sıraları
        ranked["Rank"] = np.arange(
            1, len(ranked) + 1
        )

        # Eşit en yüksek skorlu alternatifleri belirle
        first_mask = ranked["Selection_Score"].eq(
            ranked["Selection_Score"].iloc[0]
        )

        ranked["Is_Tied_First"] = (
            first_mask & (first_mask.sum() > 1)
        )

        # Sonuçları model bazında sakla
        results[model_name] = ranked

    return results


# Bağımsız modül testi
if __name__ == "__main__":

    from .resources import load_resources, PROJECT_DIR

    # Eğitilmiş modelleri yükle
    resources = load_resources()

    # Daha önce kaydedilen test referansını oku
    reference_path = (
        PROJECT_DIR
        / "tests"
        / "fixtures"
        / "common_test_reference.csv"
    )

    reference = pd.read_csv(
        reference_path,
        float_precision="round_trip"
    )

    # Referans veri kontrolleri
    assert len(reference) == 86

    assert reference["request_id"].nunique() == 31

    tested_requests = 0
    tested_rankings = 0

    # Her satın alma talebini ayrı değerlendir
    for request_id, group in reference.groupby("request_id"):

        results = evaluate_ml(
            alternatives=group,
            models=resources["models"],
            features=resources["features"]
        )

        for model_name, result in results.items():

            # Notebook'taki referans sonuçları
            expected = (
                group[
                    ["supplier_id", f"ML - {model_name}"]
                ]
                .rename(
                    columns={
                        f"ML - {model_name}": "Selection_Score"
                    }
                )
                .sort_values(
                    ["Selection_Score", "supplier_id"],
                    ascending=[False, True]
                )
                .reset_index(drop=True)
            )

            # Tedarikçi sıralamalarının karşılaştırılması
            assert (
                result["supplier_id"].tolist()
                == expected["supplier_id"].tolist()
            ), (
                f"{request_id} - {model_name}: "
                "Sıralama uyuşmuyor."
            )

            # Seçim skorlarının karşılaştırılması
            np.testing.assert_allclose(
                result["Selection_Score"].to_numpy(),
                expected["Selection_Score"].to_numpy(),
                rtol=1e-8,
                atol=1e-10,
                err_msg=(
                    f"{request_id} - {model_name}: "
                    "Skorlar uyuşmuyor."
                )
            )

            tested_rankings += 1

        tested_requests += 1

    # Genel test kontrolleri
    assert tested_requests == 31
    assert tested_rankings == 186

    print(
        "Kontrol edilen ML modeli:",
        len(resources["models"])
    )

    print(
        "Kontrol edilen talep:",
        tested_requests
    )

    print(
        "Kontrol edilen model-talep sıralaması:",
        tested_rankings
    )

    print(
        "Tüm ML skor ve sıralama kontrolleri başarılı."
    )
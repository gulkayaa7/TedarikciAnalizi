import numpy as np
import pandas as pd

from .validation import validate_alternatives


def evaluate_topsis(alternatives, config, methods=None):

    # Tedarikçi alternatiflerinin doğrulanması
    data = validate_alternatives(alternatives)

    criteria = config["criteria"]
    directions = config["criterion_directions"]
    weights = config["topsis_weights"]

    # Değerlendirilecek TOPSIS yöntemleri
    if methods is None:
        methods = list(weights)

    if not methods or any(
        method not in weights for method in methods
    ):

        raise ValueError(
            "Geçerli bir TOPSIS yöntemi seçilmelidir."
        )

    # Karar matrisinin hazırlanması
    values = data[criteria].to_numpy(dtype=float)

    # Vektör normalizasyonu
    with np.errstate(over="ignore", under="ignore"):

        norms = np.sqrt(
            (values ** 2).sum(axis=0)
        )

    # Normalizasyon kontrolleri
    if not np.isfinite(norms).all():

        raise ValueError(
            "Kriter değerleri TOPSIS hesaplama aralığını aşıyor."
        )

    if (
        (norms == 0) & (values != 0).any(axis=0)
    ).any():

        raise ValueError(
            "Kriter değerleri TOPSIS için aşırı küçük."
        )

    normalized = np.divide(
        values,
        norms,
        out=np.zeros_like(values),
        where=norms > 0
    )

    # Minimize edilecek kriterlerin belirlenmesi
    minimize = np.array([
        directions[criterion] == "min"
        for criterion in criteria
    ])

    # TOPSIS sonuçlarının saklanması
    results = {}

    for method in methods:

        # İlgili yöntemin kriter ağırlıkları
        method_weights = np.array([
            weights[method][criterion]
            for criterion in criteria
        ], dtype=float)

        # Ağırlıklı normalize karar matrisi
        weighted = normalized * method_weights

        # Minimum ve maksimum değerler
        minimum = weighted.min(axis=0)
        maximum = weighted.max(axis=0)

        # Pozitif ideal çözüm
        positive_ideal = np.where(
            minimize,
            minimum,
            maximum
        )

        # Negatif ideal çözüm
        negative_ideal = np.where(
            minimize,
            maximum,
            minimum
        )

        # Pozitif ideal çözüme uzaklık
        s_positive = np.sqrt(
            ((weighted - positive_ideal) ** 2).sum(axis=1)
        )

        # Negatif ideal çözüme uzaklık
        s_negative = np.sqrt(
            ((weighted - negative_ideal) ** 2).sum(axis=1)
        )

        # TOPSIS formülünün paydası
        denominator = s_positive + s_negative

        ranked = data[["supplier_id"]].copy()

        # İdeal çözümler ayırt edilemiyorsa skor üretme
        if (denominator <= 1e-12).any():

            ranked["TOPSIS_Score"] = np.nan

            ranked["Rank"] = pd.NA

            ranked["Is_Tied_First"] = False

            ranked["Status"] = "Undefined"

            results[method] = ranked

            continue

        # TOPSIS yakınlık katsayılarının hesaplanması
        scores = s_negative / denominator

        # Skorların geçerlilik kontrolü
        if (
            not np.isfinite(scores).all()
            or (scores < 0).any()
            or (scores > 1).any()
        ):

            raise ValueError(
                f"{method}: Geçersiz TOPSIS skoru."
            )

        ranked["TOPSIS_Score"] = scores

        # Nihai talep değerlendirmesindeki sıralama kuralı
        ranked = ranked.sort_values(
            ["TOPSIS_Score", "supplier_id"],
            ascending=[False, True]
        ).reset_index(drop=True)

        ranked["Rank"] = np.arange(
            1, len(ranked) + 1
        )

        # Eşit en yüksek skorların kontrolü
        first_mask = ranked["TOPSIS_Score"].eq(
            ranked["TOPSIS_Score"].iloc[0]
        )

        ranked["Is_Tied_First"] = (
            first_mask & (first_mask.sum() > 1)
        )

        ranked["Status"] = "Success"

        results[method] = ranked

    return results


# Bağımsız TOPSIS modülü testi
if __name__ == "__main__":

    from .resources import load_resources, PROJECT_DIR

    resources = load_resources()

    # Ortak test referansının okunması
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

    assert len(reference) == 86

    assert reference["request_id"].nunique() == 31

    tested_requests = 0
    tested_rankings = 0

    # Her talebin ayrı değerlendirilmesi
    for request_id, group in reference.groupby("request_id"):

        results = evaluate_topsis(
            group,
            resources["config"]
        )

        for method, result in results.items():

            # Hesaplama durumunun kontrolü
            assert result["Status"].eq("Success").all(), (
                f"{request_id} - {method}: "
                "TOPSIS sonucu hesaplanamadı."
            )

            # Notebook'taki referans sonuçları
            expected = (
                group[
                    ["supplier_id", f"TOPSIS - {method}"]
                ]
                .rename(
                    columns={
                        f"TOPSIS - {method}": "TOPSIS_Score"
                    }
                )
                .sort_values(
                    ["TOPSIS_Score", "supplier_id"],
                    ascending=[False, True]
                )
                .reset_index(drop=True)
            )

            # Tedarikçi sıralamalarının karşılaştırılması
            assert (
                result["supplier_id"].tolist()
                == expected["supplier_id"].tolist()
            ), (
                f"{request_id} - {method}: "
                "Sıralama uyuşmuyor."
            )

            # TOPSIS skorlarının karşılaştırılması
            np.testing.assert_allclose(
                result["TOPSIS_Score"].to_numpy(),
                expected["TOPSIS_Score"].to_numpy(),
                rtol=1e-10,
                atol=1e-12,
                err_msg=(
                    f"{request_id} - {method}: "
                    "Skorlar uyuşmuyor."
                )
            )

            tested_rankings += 1

        tested_requests += 1

    assert tested_requests == 31

    assert tested_rankings == 124

    # Tamamen eşit alternatiflerin kontrolü
    equal_data = pd.DataFrame({
        "supplier_id": ["A", "B"],
        "unit_cost": [1200, 1200],
        "quality_score": [90, 90],
        "lead_time_days": [20, 20],
        "risk_score": [15, 15],
        "esg_score": [80, 80]
    })

    equal_results = evaluate_topsis(
        equal_data,
        resources["config"]
    )

    for result in equal_results.values():

        assert result["Status"].eq("Undefined").all()

        assert result["TOPSIS_Score"].isna().all()

        assert result["Rank"].isna().all()

    # Sıfır değerli bir kriterin normalizasyon kontrolü
    zero_data = equal_data.copy()

    zero_data["risk_score"] = 0

    zero_data["unit_cost"] = [1000, 1200]

    zero_results = evaluate_topsis(
        zero_data,
        resources["config"]
    )

    for result in zero_results.values():

        assert result["Status"].eq("Success").all()

        assert np.isfinite(result["TOPSIS_Score"]).all()

        assert result.iloc[0]["supplier_id"] == "A"

    # Genel test sonuçları
    print(
        "Kontrol edilen TOPSIS yöntemi:",
        len(resources["config"]["topsis_weights"])
    )

    print(
        "Kontrol edilen talep:",
        tested_requests
    )

    print(
        "Kontrol edilen yöntem-talep sıralaması:",
        tested_rankings
    )

    print(
        "Tamamen eşit alternatif kontrolü: Başarılı"
    )

    print(
        "Sıfır değerli kriter kontrolü: Başarılı"
    )

    print(
        "Tüm TOPSIS skor ve sıralama kontrolleri başarılı."
    )
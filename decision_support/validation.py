import numpy as np
import pandas as pd


CRITERIA = [
    "unit_cost",
    "quality_score",
    "lead_time_days",
    "risk_score",
    "esg_score"
]

REQUIRED_COLUMNS = ["supplier_id"] + CRITERIA

CRITERION_NAMES = {
    "unit_cost": "Birim maliyet",
    "quality_score": "Kalite puanı",
    "lead_time_days": "Teslimat süresi",
    "risk_score": "Risk puanı",
    "esg_score": "ESG puanı"
}


def validate_alternatives(data):

    # Veri yapısının kontrolü
    if not isinstance(data, pd.DataFrame):

        raise ValueError(
            "Tedarikçi bilgileri tablo biçiminde olmalıdır."
        )

    # Alternatif sayısının kontrolü
    if len(data) not in (2, 3):

        raise ValueError(
            "Lütfen iki veya üç tedarikçi girin."
        )

    # Sütun kontrolleri
    if not data.columns.is_unique:

        raise ValueError(
            "Tekrarlanan sütun adı bulunuyor."
        )

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in data.columns
    ]

    if missing:

        raise ValueError(
            f"Eksik sütunlar: {', '.join(missing)}"
        )

    # Yalnızca değerlendirmede kullanılacak alanları al
    validated = (
        data[REQUIRED_COLUMNS]
        .copy()
        .reset_index(drop=True)
    )

    # Tedarikçi kimliklerinin kontrolü
    if validated["supplier_id"].isna().any():

        raise ValueError(
            "Tedarikçi adı veya kodu boş bırakılamaz."
        )

    validated["supplier_id"] = (
        validated["supplier_id"]
        .astype(str)
        .str.strip()
    )

    if validated["supplier_id"].eq("").any():

        raise ValueError(
            "Tedarikçi adı veya kodu boş bırakılamaz."
        )

    if validated["supplier_id"].str.casefold().duplicated().any():

        raise ValueError(
            "Tedarikçi adları veya kodları benzersiz olmalıdır."
        )

    # Kriter değerlerinin kontrolü
    for criterion in CRITERIA:

        label = CRITERION_NAMES[criterion]

        if validated[criterion].isna().any():

            raise ValueError(
                f"{label}: Eksik değer bulunuyor."
            )

        if validated[criterion].map(
            lambda value: isinstance(value, (bool, np.bool_))
        ).any():

            raise ValueError(
                f"{label}: Geçerli bir sayı girin."
            )

        try:

            numeric = pd.to_numeric(
                validated[criterion],
                errors="raise"
            )

            if pd.api.types.is_complex_dtype(numeric):

                raise ValueError(
                    "Karmaşık sayı kullanılamaz."
                )

            validated[criterion] = numeric.astype("float64")

        except (ValueError, TypeError, OverflowError) as error:

            raise ValueError(
                f"{label}: Geçerli bir sayı girin."
            ) from error

        if not np.isfinite(
            validated[criterion].to_numpy()
        ).all():

            raise ValueError(
                f"{label}: Sonlu bir değer girin."
            )

    # Birim maliyet kontrolü
    if (validated["unit_cost"] <= 0).any():

        raise ValueError(
            "Birim maliyet sıfırdan büyük olmalıdır."
        )

    # Teslimat süresi kontrolü
    if (validated["lead_time_days"] < 0).any():

        raise ValueError(
            "Teslimat süresi negatif olamaz."
        )

    # Kalite, risk ve ESG puanlarının kontrolü
    for criterion in [
        "quality_score",
        "risk_score",
        "esg_score"
    ]:

        if not validated[criterion].between(0, 100).all():

            raise ValueError(
                f"{CRITERION_NAMES[criterion]} "
                "0 ile 100 arasında olmalıdır."
            )

    return validated


# Bağımsız girdi doğrulama testleri
if __name__ == "__main__":

    example = pd.DataFrame({
        "supplier_id": ["A", "B", "C"],
        "unit_cost": [1200, 1150, 1300],
        "quality_score": [90, 85, 93],
        "lead_time_days": [20, 25, 18],
        "risk_score": [15, 20, 12],
        "esg_score": [80, 75, 82]
    })

    validated = validate_alternatives(example)

    print("Geçerli girdi kontrolü: Başarılı")

    # Geçersiz veri örnekleri
    test_cases = {
        "Tek alternatif":
            example.iloc[:1],

        "Tekrarlanan tedarikçi":
            example.assign(supplier_id=["A", "A", "C"]),

        "Sıfır maliyet":
            example.assign(unit_cost=[0, 1150, 1300]),

        "Negatif teslimat":
            example.assign(lead_time_days=[-1, 25, 18]),

        "Geçersiz kalite":
            example.assign(quality_score=[101, 85, 93]),

        "Geçersiz risk":
            example.assign(risk_score=[-1, 20, 12]),

        "Geçersiz ESG":
            example.assign(esg_score=[80, 75, 110]),

        "Eksik değer":
            example.assign(quality_score=[np.nan, 85, 93]),

        "Sonsuz değer":
            example.assign(unit_cost=[np.inf, 1150, 1300]),

        "Sayısal olmayan değer":
            example.assign(unit_cost=["metin", 1150, 1300]),

        "Eksik sütun":
            example.drop(columns="esg_score")
    }

    for name, invalid_data in test_cases.items():

        try:

            validate_alternatives(invalid_data)

        except ValueError:

            print(f"{name} kontrolü: Başarılı")

        else:

            raise AssertionError(
                f"Hatalı veri kabul edildi: {name}"
            )

    print("\nTüm girdi doğrulama testleri başarılı.")
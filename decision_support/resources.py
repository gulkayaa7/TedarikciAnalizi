import json
import platform
from pathlib import Path
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent.parent
ARTIFACT_DIR = PROJECT_DIR / "artifacts"


def load_resources():

    # Uygulamanın ihtiyaç duyduğu dosyalar
    model_path = ARTIFACT_DIR / "ml_models.joblib"
    config_path = ARTIFACT_DIR / "decision_config.json"
    performance_path = ARTIFACT_DIR / "comparison_performance.csv"

    # Gerekli dosyaların kontrolü
    for path in (model_path, config_path, performance_path):

        if not path.is_file():
            raise FileNotFoundError(
                f"Gerekli dosya bulunamadı: {path}"
            )

    # Kendi oluşturduğumuz model dosyasını yükle
    model_package = joblib.load(model_path)

    # Yapılandırma dosyasını yükle
    with open(config_path, encoding="utf-8") as file:
        config = json.load(file)

    # Performans sonuçlarını yükle
    performance = pd.read_csv(
        performance_path,
        float_precision="round_trip"
    )

    # Kütüphane sürümlerinin kontrolü
    for package, expected in model_package["versions"].items():

        installed = (
            platform.python_version()
            if package == "python"
            else version(package)
        )

        if installed != expected:

            raise RuntimeError(
                f"Sürüm uyuşmazlığı: {package}. "
                f"Beklenen: {expected}, Kurulu: {installed}"
            )

    models = model_package["models"]
    features = model_package["features"]

    # Beklenen ML modelleri
    expected_models = {
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "SVM",
        "XGBoost",
        "CatBoost"
    }

    if set(models) != expected_models:
        raise ValueError(
            "Kayıtlı model listesi eksik veya hatalı."
        )

    # Yapılandırma sürümünün kontrolü
    if config["schema_version"] != 1:
        raise ValueError(
            "Desteklenmeyen yapılandırma sürümü."
        )

    criteria = config["criteria"]

    # ML girdi sırasının kontrolü
    expected_features = [
        "log_relative_cost" if col == "unit_cost" else col
        for col in criteria
    ]

    if features != expected_features:
        raise ValueError(
            "ML girdi sırası yapılandırmayla uyuşmuyor."
        )

    # TOPSIS ağırlıklarının doğrulanması
    weights = config["topsis_weights"]

    if set(weights) != {"Equal", "Entropy", "CRITIC", "AHP"}:
        raise ValueError(
            "TOPSIS ağırlıklandırma yöntemi eksik."
        )

    for method, method_weights in weights.items():

        if set(method_weights) != set(criteria):
            raise ValueError(
                f"{method}: Kriterler uyuşmuyor."
            )

        values = np.array(
            [method_weights[col] for col in criteria],
            dtype=float
        )

        if (
            not np.isfinite(values).all()
            or (values < 0).any()
            or not np.isclose(
                values.sum(), 1.0, rtol=0, atol=1e-12
            )
        ):
            raise ValueError(
                f"{method}: Geçersiz kriter ağırlıkları."
            )

    # TOPSIS ve Gemini AHP ağırlıklarının uyumu
    if weights["AHP"] != config["gemini"]["ahp_weights"]:

        raise ValueError(
            "TOPSIS ve Gemini AHP ağırlıkları uyuşmuyor."
        )

    # Performans tablosunun doğrulanması
    if (
        len(performance) != 12
        or not performance["Total_Requests"].eq(31).all()
    ):
        raise ValueError(
            "Deneysel performans tablosu hatalı."
        )

    # Uygulamaya gerekli kaynakları döndür
    return {
        "models": models,
        "features": features,
        "config": config,
        "performance": performance
    }


# Modülün bağımsız çalıştırılması durumunda kontrol
if __name__ == "__main__":

    resources = load_resources()

    print("Kütüphane sürümleri: Uyumlu")

    print(
        "Yüklenen ML modeli:",
        len(resources["models"])
    )

    print(
        "ML girdi değişkenleri:",
        resources["features"]
    )

    print(
        "TOPSIS yöntemi:",
        len(resources["config"]["topsis_weights"])
    )

    print(
        "Gemini modeli:",
        resources["config"]["gemini"]["model"]
    )

    print(
        "Performans tablosundaki yöntem:",
        len(resources["performance"])
    )

    print(
        "Tüm uygulama kaynakları başarıyla yüklendi."
    )
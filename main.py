
from pathlib import Path
import pandas as pd

# Proje klasörünü ve veri klasörünü bul
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"

# Veri dosyalarını oku
awards = pd.read_csv(DATA_DIR / "historical_awards.csv")
pricing = pd.read_csv(DATA_DIR / "pricing.csv")
suppliers = pd.read_csv(DATA_DIR / "suppliers.csv")
requests = pd.read_json(DATA_DIR / "requests.json")

# Dosyaların boyutlarını göster
print("HISTORICAL AWARDS:", awards.shape)
print("PRICING:", pricing.shape)
print("SUPPLIERS:", suppliers.shape)
print("REQUESTS:", requests.shape)

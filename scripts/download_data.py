import shutil
from pathlib import Path
import kagglehub

kagglehub.login()

DATA_PATH = kagglehub.competition_download("nyc-taxi-trip-duration")

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

shutil.copytree(DATA_PATH, DATA_DIR, dirs_exist_ok=True)

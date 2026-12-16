from pathlib import Path

import requests

URL = "https://mcauleylab.ucsd.edu/public_datasets/gdrive/fitrec/endomondoMeta.json.gz"
DATA = Path("data")
TARGET = DATA / "endomondoMeta.json.gz"
CHUNK = 1024 * 1024

DATA.mkdir(exist_ok=True)

if TARGET.exists():
    print(f"Already downloaded: {TARGET} ({TARGET.stat().st_size / 1e9:.2f} GB)")
else:
    partial = TARGET.with_suffix(".part")
    with requests.get(URL, stream=True, timeout=60) as response:
        response.raise_for_status()
        with open(partial, "wb") as f:
            for i, chunk in enumerate(response.iter_content(CHUNK)):
                f.write(chunk)
                if i % 100 == 0:
                    print(f"{(i + 1) * CHUNK / 1e9:.2f} GB")
    partial.rename(TARGET)
    print(f"Saved {TARGET} ({TARGET.stat().st_size / 1e9:.2f} GB)")

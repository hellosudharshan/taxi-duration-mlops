"""Download the NYC TLC green taxi trip records (public, no login).

    python -m src.data                       # all months in config.yaml
    python -m src.data --months 2024-01 2024-02

Files go to data/ (never committed). Already-downloaded months are skipped.
"""

import argparse

import requests

from src.config import CONFIG, month_path


def all_months() -> list[str]:
    d = CONFIG["data"]
    return [d["train_month"], d["validation_month"], *d["production_months"]]


def download(month: str) -> None:
    path = month_path(month)
    if path.exists() and path.stat().st_size > 0:
        print(f"{month}: already downloaded ({path.stat().st_size / 1e6:.1f} MB)")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    url = CONFIG["data"]["url"].format(month=month)
    print(f"{month}: downloading {url}")
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        tmp = path.with_suffix(".part")
        with tmp.open("wb") as f:
            for chunk in response.iter_content(chunk_size=1 << 20):
                f.write(chunk)
        tmp.rename(path)  # only a complete file gets the real name
    print(f"{month}: saved {path.stat().st_size / 1e6:.1f} MB")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--months", nargs="*", default=None)
    args = parser.parse_args(argv)
    for month in args.months or all_months():
        download(month)


if __name__ == "__main__":
    main()

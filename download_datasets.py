"""Download the public data files once, separately from application startup."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

DATA_DIR = Path(__file__).resolve().parent / "datasets"
SOURCES = {
    "goemotions": "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data",
    "offensive": "https://raw.githubusercontent.com/cardiffnlp/tweeteval/main/datasets/offensive",
}

# SHA-256 hashes identify the files used for the counts in docs/datasets.md.
FILES = {
    "goemotions/emotions.txt": "45c3ef86782d2a4d7fedcd6d8c111aa0d0e94720689bd164fac94fefb4495a89",
    "goemotions/train.tsv": "1c254a142be5c00e80d819b9ae1bbd36d94b2eeb8f4b1271846508d57e57d9c5",
    "goemotions/dev.tsv": "575489c079c9de1097062a01738f998590d6b7ead66dd1c9fd1d2ba01fd8bc62",
    "goemotions/test.tsv": "0587b2dd8b27b97352adbfc3fb083d46005c8946657fdc2b1ca8b1cc7f1f8be4",
    "offensive/train_text.txt": "78a7a32e38b10af7d8970b008bf17f661c8d0a90dad145fa0fa6a944669650db",
    "offensive/train_labels.txt": "c0b7d6ebdaa4ebcf6fc557ef1e775d92eda160218a0e3b1dd48eb8234dc892a6",
    "offensive/val_text.txt": "816f36d180c35f15a5104838cb73856a0bef42043482fe738f3481b06242a55c",
    "offensive/val_labels.txt": "ed2deb776bd1c52fb8221fadd3360e32d9dfe46842d78053528126e46363a258",
    "offensive/test_text.txt": "25b08c3333c26190f1023961c4508ec9aab24d4722b1a3ea7a6040724c120547",
    "offensive/test_labels.txt": "41d05a7aa0b01f5dafab21b95adb4f979cb4226c046ff315702774d10dac1605",
}


def download_datasets() -> None:
    """Download missing files and check each file against its published copy."""
    for name, checksum in FILES.items():
        path = DATA_DIR / name
        already_downloaded = path.exists()
        if already_downloaded:
            data = path.read_bytes()
        else:
            dataset, filename = name.split("/")
            url = f"{SOURCES[dataset]}/{filename}"
            print(f"Downloading {name}")
            with urlopen(url, timeout=60) as response:
                data = response.read()

        # Check the contents before saving anything to disk.
        if sha256(data).hexdigest() != checksum:
            raise ValueError(f"Unexpected contents for {name}. Check the dataset version.")
        if not already_downloaded:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        print(f"Verified {name}")


if __name__ == "__main__":
    download_datasets()

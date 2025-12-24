import os
import requests
import tarfile
import hashlib
import json
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

def calculate_sha256(file_path):
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()

def download_and_extract(url: str, data_dir: str):
    raw_dir = os.path.join(data_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    
    target_path = os.path.join(raw_dir, "titanic.tgz")
    source_json_path = os.path.join(raw_dir, "source.json")
    
    if not os.path.exists(target_path):
        logger.info(f"Downloading data from {url}...")
        response = requests.get(url, stream=True)
        response.raise_for_status()
        with open(target_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        logger.info("Download complete.")
    else:
        logger.info("Data already exists, skipping download.")

    logger.info(f"Extracting {target_path}...")
    with tarfile.open(target_path, "r:gz") as tar:
        tar.extractall(path=raw_dir)
    
    files = os.listdir(raw_dir)
    source_info = {
        "url": url,
        "download_time": datetime.now().isoformat(),
        "sha256": calculate_sha256(target_path),
        "files": files
    }
    with open(source_json_path, "w") as f:
        json.dump(source_info, f, indent=4)
    logger.info(f"Source info saved to {source_json_path}")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    download_and_extract("https://homl.info/titanic.tgz", "data")

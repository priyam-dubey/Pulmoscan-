import os
import zipfile
import gdown
from pathlib import Path
from pulmoscan.Logger import logger
from pulmoscan.Entity import DataIngestionConfig


class DataIngestion:
    """
    Downloads the chest X-ray dataset from Google Drive
    and extracts it to the configured artifacts directory.
    """

    def __init__(self, config: DataIngestionConfig):
        self.config = config

    def download_dataset(self):
        """Download the zipped dataset if not already present."""
        if not os.path.exists(self.config.local_data_file):
            logger.info("Downloading chest X-ray dataset from Google Drive ...")
            file_id = self.config.source_url.split("/d/")[1].split("/")[0]
            prefix = "https://drive.google.com/uc?export=download&id="
            gdown.download(prefix + file_id, str(self.config.local_data_file))
            logger.info(f"Dataset saved to: {self.config.local_data_file}")
        else:
            logger.info(f"Dataset already exists, skipping download.")

    def extract_dataset(self):
        """Unzip the downloaded archive into the unzip directory."""
        unzip_path = self.config.unzip_dir
        os.makedirs(unzip_path, exist_ok=True)
        logger.info(f"Extracting dataset to: {unzip_path}")
        with zipfile.ZipFile(self.config.local_data_file, "r") as zf:
            zf.extractall(unzip_path)
        logger.info("Extraction complete.")

    def run(self):
        self.download_dataset()
        self.extract_dataset()

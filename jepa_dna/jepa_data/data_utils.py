# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Third-party URL notices for this file (Python packages: THIRD_PARTY_NOTICES.md):
# - https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz — LicenseRef-UCSC-Genome-Browser

"""Local file/download helpers for JEPA data loading (vendored from Sense.ai utils.fileutils)."""

import gzip
import logging
import os
import shutil


def download_file_from_url(url: str, local_path: str) -> None:
    """
    Download a file from a URL with progress reporting.

    Args:
        url: URL to download from
        local_path: Local path to save the file to
    """
    import urllib.request

    local_dir = os.path.dirname(local_path)
    if local_dir:
        os.makedirs(local_dir, exist_ok=True)

    logging.info(f"Downloading from: {url}")

    def reporthook(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            percent = min(100, downloaded * 100 / total_size)
            print(f"\r  Progress: {percent:.1f}% ({downloaded / 1e6:.1f} MB)", end="", flush=True)

    urllib.request.urlretrieve(url, local_path, reporthook)
    print()


UCSC_HG38_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz"


def ensure_reference_genome(reference_genome_path: str) -> None:
    """
    Download hg38 reference genome if it doesn't exist.

    Downloads from UCSC (~3GB compressed, ~3.1GB uncompressed).

    Args:
        reference_genome_path: Path where hg38.fa should be saved
    """
    if os.path.exists(reference_genome_path):
        return

    ref_dir = os.path.dirname(reference_genome_path)
    os.makedirs(ref_dir, exist_ok=True)

    gz_path = reference_genome_path + ".gz"

    logging.info("Downloading reference genome hg38.fa (~3GB)...")
    logging.info(f"Source: {UCSC_HG38_URL}")
    logging.info("This may take several minutes...")

    download_file_from_url(UCSC_HG38_URL, gz_path)

    logging.info("Extracting hg38.fa.gz...")
    with gzip.open(gz_path, "rb") as f_in:
        with open(reference_genome_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)

    os.remove(gz_path)
    logging.info(f"Reference genome saved to: {reference_genome_path}")

# Third-Party Notices and Attributions

This document lists third-party open source software, remote models and datasets, and the **GFMBench-API** evaluation library used with **JEPA-DNA**. SPDX License List short identifiers are used where applicable. Custom or site-specific terms are indicated with `LicenseRef-*` (see project `LICENSE` and upstream sites for full text).

---

## Python packages (direct dependencies in `requirements.txt`)

The table below matches the dependency set aligned with [GFMBench-API](https://github.com/nvidia/gfmbench-api), plus **`adabelief-pytorch`**, which JEPA pretraining uses and which is not part of the upstream GFMBench-API `requirements.txt` pin set.

| Component | SPDX or license identifier | Notes |
|-----------|----------------------------|--------|
| adabelief_pytorch | MIT | |
| aiohappyeyeballs | PSF-2.0 | |
| aiohttp | Apache-2.0 | |
| aiosignal | Apache-2.0 | |
| anyio | MIT | |
| attrs (python-attrs) | MIT | |
| biopython | LicenseRef-Biopython | Biopython License Agreement |
| certifi (python-certifi) | ISC | |
| charset-normalizer | MIT | |
| click | BSD-3-Clause | |
| datasets | Apache-2.0 | |
| dill (python-dill) | MIT | |
| einops | MIT | |
| filelock | Unlicense | |
| frozenlist | Apache-2.0 | |
| fsspec (filesystem_spec) | BSD-3-Clause | |
| h11 | MIT | |
| hf-xet | Apache-2.0 | |
| httpcore | BSD-3-Clause | |
| httpx | BSD-3-Clause | |
| huggingface_hub | Apache-2.0 | |
| idna | BSD-3-Clause | |
| Jinja2 (jinjapython) | BSD-3-Clause | |
| joblib | BSD-3-Clause | |
| MarkupSafe | BSD-3-Clause | |
| mpmath | BSD-3-Clause | |
| multidict | Apache-2.0 | |
| multiprocess (multi_process) | BSD-3-Clause | |
| networkx | BSD-3-Clause | |
| numpy | BSD-3-Clause | |
| pandas | BSD-3-Clause | |
| propcache | Apache-2.0 | |
| pyarrow | Apache-2.0 | |
| pyfaidx | BSD-3-Clause | |
| python-dateutil | Apache-2.0 | |
| pytz | MIT | |
| PyYAML | MIT | |
| regex | CNRI-Python AND Apache-2.0 | Dual-licensed; check upstream |
| requests (psf-requests) | Apache-2.0 | |
| safetensors | Apache-2.0 | |
| scikit-learn | BSD-3-Clause | |
| scipy | BSD-3-Clause | |
| shellingham | ISC | |
| six | MIT | |
| sympy | BSD-3-Clause | |
| threadpoolctl | BSD-3-Clause | |
| tokenizers | Apache-2.0 | |
| torch | BSD-3-Clause | PyTorch; see [PyTorch license](https://github.com/pytorch/pytorch/blob/master/LICENSE) |
| tqdm | MIT AND MPL-2.0 | Dual-licensed; check upstream |
| transformers | Apache-2.0 | |
| triton | MIT | |
| typer-slim | MIT | |
| typing_extensions | PSF-2.0 | |
| tzdata | Apache-2.0 | |
| urllib3 | MIT | |
| xxhash | BSD-3-Clause | |
| yarl | Apache-2.0 | |

---

## Upstream evaluation library

| Resource | URL | SPDX or license identifier |
|----------|-----|----------------------------|
| GFMBench-API | https://github.com/nvidia/gfmbench-api | Apache-2.0 |

---

## Models and data (remote resources)

The following remote models and datasets may be used by JEPA-DNA workflows (names, URLs, and license notes per internal OSRB listing). Confirm current terms on each upstream page before use or redistribution.

| Resource | URL | License / notes |
|----------|-----|-----------------|
| DNABERT k-mer (default HF id) | https://huggingface.co/armheb/DNA_bert_6 | Not clearly declared on the card; confirm before use. |
| DNABERT-2-117M | https://huggingface.co/zhihan1996/DNABERT-2-117M | Apache 2.0 (per Hub / model LICENSE). |
| Caduceus-PS (default) | https://huggingface.co/kuleshov-group/caduceus-ps_seqlen-131k_d_model-256_n_layer-16 | Apache 2.0 (Caduceus project / model card). |
| Caduceus-PH | https://huggingface.co/kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16 | Same as Caduceus-PS row. |
| NTv3 8M (pretrained) | https://huggingface.co/InstaDeepAI/NTv3_8M_pre | Custom “other” on Hub: non-commercial and other limits in the model card; gated. |
| NTv3 100M (pretrained) | https://huggingface.co/InstaDeepAI/NTv3_100M_pre | Same family as 8M; read the live card. |
| HyenaDNA tiny 16k | https://huggingface.co/LongSafari/hyenadna-tiny-16k-seqlen-d128-hf | Upstream HyenaDNA code Apache 2.0; confirm Hub card for weights. |
| Nucleotide Transformer downstream tasks (default dataset) | https://huggingface.co/datasets/InstaDeepAI/nucleotide_transformer_downstream_tasks | CC BY-NC-SA 4.0 via InstaDeep Nucleotide Transformer LICENSE.md (non-commercial). |
| OpenGenome2 | https://huggingface.co/datasets/arcinstitute/opengenome2 | Apache 2.0 on dataset page; still cite underlying databases. |
| Human hg38 per-chromosome FASTA | https://hgdownload.soe.ucsc.edu/goldenPath/hg38/chromosomes (chr*.fa.gz) | UCSC download policy + per-assembly README; cite UCSC. |
| Mouse mm39 genome FASTA | https://hgdownload.soe.ucsc.edu/goldenPath/mm39/bigZips/mm39.fa.gz | Same UCSC terms as hg38 row. |
| Zebrafish danRer11 | https://hgdownload.soe.ucsc.edu/goldenPath/danRer11/bigZips/danRer11.fa.gz | Same. |
| D. melanogaster dm6 | https://hgdownload.soe.ucsc.edu/goldenPath/dm6/bigZips/dm6.fa.gz | Same. |
| C. elegans ce11 | https://hgdownload.soe.ucsc.edu/goldenPath/ce11/bigZips/ce11.fa.gz | Same. |
| A. thaliana TAIR10 (Ensembl Plants) | https://ftp.ensemblgenomes.ebi.ac.uk/pub/plants/release-57/fasta/arabidopsis_thaliana/dna/Arabidopsis_thaliana.TAIR10.dna.toplevel.fa.gz | Ensembl legal / data use terms (attribution; see Ensembl legal page). |

---

## LicenseRef notes

- **LicenseRef-UCSC-Genome-Browser:** https://genome.ucsc.edu/license/
- **LicenseRef-Ensembl-Data:** Use is subject to Ensembl / EMBL-EBI terms; see https://www.ensembl.org/info/about/legal/index.html
- **LicenseRef-NCBI-Data:** NCBI policies apply; see https://www.ncbi.nlm.nih.gov/home/about/policies/
- **LicenseRef-Biopython:** https://github.com/biopython/biopython/blob/master/LICENSE.rst

Review all upstream license and attribution requirements before redistribution or commercial use.

"""Download the public Karakalpak and Kyrgyz files, pinned to the revisions we used."""

import os

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
from huggingface_hub import hf_hub_download

SOURCES = [
    ("atikuwu/karakalpak-speech-corpus", "94b4b5f9541f49a30eb927c0a7da532b8c88704b", "data/hf/kaa",
     ["data/validation-00000-of-00001.parquet", "data/train-00000-of-00008.parquet", "data/train-00001-of-00008.parquet"]),
    ("google/fleurs", "70bb2e84b976b7e960aa89f1c648e09c59f894dd", "data/hf/fleurs",
     ["data/ky_kg/test.tsv", "data/ky_kg/audio/test.tar.gz"]),
]

for repo, revision, folder, files in SOURCES:
    for name in files:
        print(hf_hub_download(repo, name, repo_type="dataset", revision=revision, local_dir=folder), flush=True)

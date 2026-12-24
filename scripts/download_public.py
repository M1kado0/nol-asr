import os
os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN']='1'
from huggingface_hub import hf_hub_download as g
r='94b4b5f9541f49a30eb927c0a7da532b8c88704b'
for f in ('data/validation-00000-of-00001.parquet','data/train-00000-of-00008.parquet','data/train-00001-of-00008.parquet'):
    print(g('atikuwu/karakalpak-speech-corpus',f,repo_type='dataset',revision=r,local_dir='data/hf/kaa'),flush=True)
for f in ('data/ky_kg/test.tsv','data/ky_kg/audio/test.tar.gz'):
    print(g('google/fleurs',f,repo_type='dataset',local_dir='data/hf/fleurs'),flush=True)

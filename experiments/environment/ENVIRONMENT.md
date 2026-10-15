# Compute environment (captured 2026-10-15T15:42:17-07:00)

```
NVIDIA GeForce RTX 3080 Ti Laptop GPU, 16384 MiB, 596.08
CPU(s):                               20
Model name:                           12th Gen Intel(R) Core(TM) i9-12900HK
Mem:            23Gi       9.0Gi       1.9Gi       3.2Mi        12Gi        14Gi
6.6.87.2-microsoft-standard-WSL2
base:    3.12.7 torch 2.5.1+cu121 cuda 12.1
xraygpt: 3.9.16 torch 1.12.1 cuda 11.3 transformers 4.29.0
aws-cli: aws-cli/2.38.1 Python/3.14.6 Linux/6.6.87.2-microsoft-standard-WSL2 exe/x86_64.ubuntu.24
```

Frozen package lists: requirements_base_frozen.txt.lock, requirements_xraygpt_frozen.txt.lock
Env roles: base = data/cohort pipeline + downloader; xraygpt = GILBERT/CheXbert inference (base transformers broken by torchao vs torch 2.5.1).

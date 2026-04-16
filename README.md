# POSTER
Code for our paper "Rotation, Scale, and Translation Resilient Black-box Fingerprinting
for Intellectual Property Protection of EaaS Models"

## Introduction

This repository contains code for the POSTER method proposed in our paper. POSTER is a black-box fingerprinting technique designed to protect the intellectual property of EaaS (Embedding as a Service) models. It generates robust fingerprints that are resilient to common transformations such as rotation, scaling, and translation(RST). POSTER establishes EaaS model ownership through geometric analysis of embedding space’s topological structure, rather than relying on the modified training samples or triggers. The key innovation lies in modeling the victim and suspicious embeddings as point clouds, allowing us to perform robust spatial alignment and similarity measurement, which inherently resists RST attacks. Experiments evaluated on visual and textual embedding tasks verify the superiority and applicability. 

![Introduction Screenshot](assets/result.png)

## Experiments

Set API key:

```powershell
$env:OPENAI_API_KEY="<your_key>"
```

Generate embeddings:


```bash
python text_embedding/scripts/one_click_generate.py --data-root data --output-dir text
```

For image tasks, we use https://github.com/bubbliiiing/facenet-pytorch to generate image embeddings.

Run POSTER scripts (`task_desc = 'text'`):

- `poster_main.py`: Main experiment script. It aligns victim/clean/threat embeddings, computes similarity statistics, and reports significance test results.

```bash
python poster_main.py
```

- `poster_vs_datasize_main.py`: Data-size sensitivity experiment. It repeats detection under different sample sizes to evaluate stability.

```bash
python poster_vs_datasize_main.py
```

- `poster_vs_orders_main.py`: Transformation-order comparison experiment. It compares detection performance under different orders of rotation, translation, and scaling.

```bash
python poster_vs_orders_main.py
```


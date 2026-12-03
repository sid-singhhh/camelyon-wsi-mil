# Breast Cancer Metastasis Detection in Lymph Node Slides

Weakly supervised deep learning on CAMELYON16 (399 whole-slide images): frozen ResNet-50 features at two zoom levels, attention-based multiple instance learning, tile-score baselines, and lesion-level FROC.

![Large lesion found by the tile classifier](images/fig_heat_success.png)

## Results (129 held-out test slides)
- Tile-level AUC 0.96; slide-level AUC 0.76 (attention MIL) and 0.81 (maximum tile probability, denser tiling)
- Attention beats mean pooling (p = 0.001); a zoomed-out view gives no clear benefit
- Lesion-level FROC 0.46 (stride 512) and 0.50 (stride 256)
- Main failure: tiny lesions. 25 of 49 tumor test slides have fewer than 10 tumor tiles, and AUC rises from 0.76 to 0.95 without them

![Pipeline](images/pipeline.png)
![Small lesions along the node edges are missed](images/fig_heat_miss.png)

## Run it (Google Colab, T4 GPU)
    apt-get install -y openslide-tools
    pip install openslide-python scikit-image awscli

Data is public, no account needed:
`aws s3 cp --no-sign-request s3://camelyon-dataset/CAMELYON16/images/<slide>.tif .`
Test labels: `s3://camelyon-dataset/CAMELYON16/evaluation/reference.csv`

Order: `preprocess.py`, `extract_features.py`, `cv_mil.py`, `tile_slide.py`, `froc.py` (see `run.ipynb`). Slides are downloaded one at a time and deleted after feature extraction.

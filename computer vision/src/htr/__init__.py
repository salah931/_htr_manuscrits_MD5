"""Pipeline HTR pour manuscrits médiévaux (Projet MD5).

Sous-modules :
    corpus        : chargement CATMuS, EDA, splits, scellage SHA-256.
    preprocessing : deskew, CLAHE, binarisation Sauvola, débruitage.
    segmentation  : layout (SAM) et segmentation de lignes (Kraken BLLA).
    recognition   : inférence et fine-tuning LoRA de TrOCR.
    aggregation   : scores de confiance, flags ``needs_review``, vote.
    export        : data contract JSON + PAGE XML.
    metrics       : CER, WER, IoU, intervalles de confiance bootstrap.
"""

__version__ = "0.1.0"

# HTR — Manuscrits médiévaux (CATMuS) · Projet MD5

Pipeline de **reconnaissance de texte manuscrit (HTR)** appliqué aux manuscrits
médiévaux, du scan brut jusqu'au jeu de données JSON livrable au module NLP.

> **Contexte** : Master Data/IA — module « Vision par ordinateur » (HETIC).
> Projet MD5, Volet 1/2 (Computer Vision & HTR).

## Organisation de l'équipe

| Rôle | Membre |
|------|--------|
| Responsable technique | Salah OUIKENE |
| Responsable documentation | Yougarten ezaytouni & Skander Hariga|
| Responsable expérimentation | Koceila Lemdani |
| Responsable données | Akram Zaraba |

## Architecture du pipeline

Le pipeline suit le diagramme `Pipeline HTR.canvas` du dépôt de cours :

```
page brute → [1] prétraitement → [2] layout → [3] segmentation lignes
          → [4] HTR (TrOCR) → [5] agrégation/confiance → [6] export JSON
```

| Étape | Module (`src/htr/`) | Modèle | Statut |
|-------|--------------------|--------|--------|
| 1 · Prétraitement | `preprocessing/` | — (OpenCV) | ✅ fait |
| 2 · Layout | `segmentation/` | Kraken (ordre de lecture) | ✅ fait |
| 3 · Segmentation lignes | `segmentation/` | Kraken BLLA | ✅ fait |
| 4 · HTR | `recognition/` | TrOCR + LoRA | ✅ fait (CER val 17,6 %) |
| 5 · Agrégation | `aggregation/` | confiance + `needs_review` | 🟡 partiel (pas de vote multi-modèle) |
| 6 · Export | `export/` | data contract JSON | ✅ fait |

## Reproduire les résultats

Le projet se reproduit en deux temps : **les briques locales** (CPU, validées par `pytest`)
et **les étapes GPU** (notebooks Colab, dans l'ordre).

### 1. Local (corpus, prétraitement, métriques, géométrie, data contract)

```bash
uv sync                # environnement (Python 3.12)
uv run pytest          # 48 tests — porte de sortie de toutes les phases locales
```

Artefacts locaux : analyse de corpus (`scripts/run_phase1.py` → `reports/eda/`, scellage
SHA-256 dans `dataset_nlp/corpus_manifest.json`), prétraitement (`notebooks/phase2_preprocessing.ipynb`),
métriques (`notebooks/phase3a_metrics.ipynb`).

### 2. Colab (GPU) — exécuter les notebooks dans cet ordre

| Ordre | Notebook | Produit |
|-------|----------|---------|
| 1 | `phase3b_trocr_baseline_colab.ipynb` | CER baseline (82,9 %) |
| 2 | `phase4_trocr_finetune_lora_colab.ipynb` | **adaptateur** `trocr-medieval-fr-lora.zip` (CER val 17,6 %) |
| 3 | `phase5b_kraken_segmentation_colab.ipynb` | `segmentation.xml` (polygones d'une page) |
| 4 | `phase6_pipeline_colab.ipynb` | `page_transcription.json` (page + XML + adaptateur → texte) |
| 5 | `phase8_eval_test_colab.ipynb` | CER/WER finaux sur le test scellé |

> ⚠️ Pour la Phase 6, uploader **la même image** qu'en Phase 5b (les polygones sont en pixels).

### Tester une phase (notebook)

Chaque phase a un notebook de test interactif dans `notebooks/` (visualisation,
réglage des paramètres). Lancer Jupyter :

```bash
uv run jupyter lab        # puis ouvrir notebooks/phase2_preprocessing.ipynb
```

Sélectionner le kernel du venv. La validation **automatique** de chaque phase
reste `uv run pytest`.

### 2. Dépendances HTR (TrOCR — lourd, surtout sur Colab)

```bash
uv sync --extra htr
```

### 3. Segmentation Kraken

Kraken s'installe mal sous **Windows** natif. Options : **WSL**, **Colab**, ou un
conteneur Linux. À traiter en Phase 5.

```bash
uv sync --extra segmentation   # depuis WSL/Linux
```

## Structure du dépôt

```
Rendu Projet/
├── src/htr/            # code source (corpus, preprocessing, segmentation,
│                       #              recognition, aggregation, export, metrics)
├── tests/              # suite pytest (gates de chaque phase)
├── notebooks/          # Colab (entraînement lourd)
├── experiments/        # journal.jsonl (traçabilité des runs)
├── dataset_nlp/        # sortie JSON validée (livrable NLP)
├── segmentations/      # PAGE XML / polygones
├── MODEL_CARD.md
├── CONVENTIONS_TRANSCRIPTION.md
└── DATA_SOURCES.md
```

## Choix techniques

- **Corpus** : CATMuS Medieval (HuggingFace) — lignes déjà segmentées.
- **Modèle HTR** : `microsoft/trocr-base-handwritten` fine-tuné en LoRA.
- **Modèle publié** : [salahouikene/trocr-medieval-fr-lora](https://huggingface.co/salahouikene/trocr-medieval-fr-lora)
- **Entraînement** : Google Colab (GPU T4). Le code tourne aussi en local CPU
  (lentement) pour le développement.
- **Reproductibilité** : seed fixé (`htr.seeds.fixer_seeds`), test set scellé
  par hash SHA-256.

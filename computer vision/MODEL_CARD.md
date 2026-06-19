# Model Card — HTR CATMuS Medieval (français)

## Description

- **Tâche** : reconnaissance de texte manuscrit (HTR) ligne à ligne.
- **Base** : `microsoft/trocr-base-handwritten` fine-tuné en LoRA.
- **Corpus** : CATMuS Medieval (cf. `DATA_SOURCES.md`).
- **Modèle publié** : <https://huggingface.co/salahouikene/trocr-medieval-fr-lora>

## Données d'entraînement

- **Corpus** : CATMuS Medieval, sous-ensemble **français** (cf. `DATA_SOURCES.md`).
- **56 048 lignes** FR au total, siècles **XIIe–XVIe** ; fine-tuning sur **8 000 lignes** (échantillon mélangé du split *train*).
- Splits officiels CATMuS (manuscrits disjoints, vérifié sans fuite) : train 49 201 / validation 2 712 / test 4 135.
- **Scellage SHA-256** du corpus : `dataset_nlp/corpus_manifest.json` (test : `5806e673…`).

## Performances

Baseline mesurée sur 300 lignes françaises de **validation** (TrOCR-base, zéro fine-tuning, Colab T4).

Fine-tuning : **LoRA** (r=8, α=16) sur TrOCR-base, 8 000 lignes FR train, 3 epochs, batch 8,
LR 5e-4 (Colab T4). Évalué sur 400 lignes FR de validation.

| Métrique | Baseline | Fine-tuné (validation) | **Fine-tuné (test scellé)** | Seuil validation |
|----------|----------|------------------------|------------------------------|------------------|
| CER | 82,9 % (IC95 80,3–85,4) | 17,6 % | **15,8 %** (IC95 15,3–16,3) | < 15 % |
| WER | 106,7 % | — | **49,4 %** | < 25 % |

- Évaluation finale sur **2000 lignes du split test scellé** (jamais vues, sans fuite — cf. Phase 1).
- CER par epoch (val) : 1 → 22,3 % · 3 → 17,6 %. **Gain de 67 points** vs baseline (82,9 → 15,8).
- Le CER de test (15,8 %) est **juste au-dessus du seuil de validation (15 %)**, avec un IC serré.
  Pistes pour passer dessous (Phase 4 bis) : plus de données d'entraînement (8000 → 20-49k), r=16,
  5-6 epochs, augmentations.
- WER élevé (49,4 %) mais attendu : au niveau du mot, une seule faute de caractère rend le mot faux ;
  fréquent sur le médiéval (abréviations, graphies). Le CER reste la métrique de référence.

> TrOCR-base est entraîné sur l'écriture **manuscrite anglaise moderne** : sur le français
> médiéval il **hallucine des mots anglais** (ex. réf. « Que uos iroie plus lestoire aloignant »
> → prédiction « A memo from the fore alongside »). D'où un CER quasi total. Énorme marge de
> progression pour le fine-tuning.

## Limitations et biais

- **Déséquilibre d'entraînement** : le XIIIe siècle et l'écriture *Textualis* (≈ 59 % des lignes train) dominent → le modèle est meilleur sur ce profil que sur les écritures rares.
- **Conditions hors distribution** : le XIIe siècle et l'écriture *Praegothica* n'apparaissent **qu'en test** (jamais à l'entraînement) → tirent le CER de test vers le haut.
- **Validation étroite** (XIIIe/XVe seulement) → l'early-stopping est calibré sur un sous-ensemble peu représentatif.
- Modèle **spécialisé français médiéval** ; non évalué sur d'autres langues/écritures.
- Les lignes très larges sont écrasées en 384×384 par TrOCR → perte sur les lignes longues.

## Adaptateur LoRA

Fichier : `trocr-medieval-fr-lora.zip` (~4,4 Mo — adaptateur seul, à recharger sur la base).

```python
from transformers import VisionEncoderDecoderModel
from peft import PeftModel

base = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")
model = PeftModel.from_pretrained(base, "trocr-medieval-fr-lora")  # dossier dézippé
```

> À publier sur HuggingFace pour le partage (objectif du brief).

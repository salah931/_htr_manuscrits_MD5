# Sources de données

> Contrainte 7 du brief : seuls des corpus sous licence libre (CC-BY, CC-BY-SA,
> domaine public) sont utilisés. Chaque source est citée ici avec sa licence.

## Corpus d'entraînement

| Corpus | Source | Licence | Période | Usage |
|--------|--------|---------|---------|-------|
| CATMuS Medieval | https://huggingface.co/datasets/CATMuS/medieval | **CC-BY-4.0** ✅ | VIIIᵉ-XVIIᵉ | Entraînement/éval HTR (lignes) |

### Sous-ensemble retenu (Phase 1) : français uniquement

- **56 048 lignes**, **86 manuscrits**, **87 mains**, siècles **XIIe–XVIe**.
- Splits officiels CATMuS (conservés tels quels) : train 49 201 / validation 2 712 / test 4 135.
- **Anti-fuite vérifiée** : aucun manuscrit partagé entre splits.
- Scellage SHA-256 (cf. `dataset_nlp/corpus_manifest.json`) :
  - corpus complet : `dcde3331fd7da751e30c77842c57fbac2a238ecf033fc210d9e382f5d84b0e2e`
  - test scellé : `5806e673860cc1263496e5a6…`

> **Biais connus** (à discuter dans l'article) : le XIIe siècle et l'écriture
> *Praegothica* n'apparaissent qu'en test (jamais en entraînement) ; la validation
> ne couvre que les XIIIe/XVe ; forte sur-représentation du XIIIe siècle en
> *Textualis*.

## Modèles pré-entraînés

| Modèle | Source | Licence | Usage |
|--------|--------|---------|-------|
| `microsoft/trocr-base-handwritten` | HuggingFace | **MIT** | Base du fine-tuning HTR |
| Kraken BLLA (modèle de segmentation par défaut) | https://kraken.re | **Apache-2.0** | Segmentation de lignes |

Toutes deux compatibles avec un usage de recherche.

## Données end-to-end (pages entières)

| Page | Source | Licence |
|------|--------|---------|
| *Roman de la Rose*, BnF (Gallica `btv1b6000369q`, f. 8) | dépôt de cours / Gallica | Domaine public |

> Jeu de référence pour l'IoU de segmentation : à fournir par l'équipe pédagogique (≥ 50 lignes).
> La fonction d'évaluation est prête (`htr.segmentation.geometry.mean_best_iou`).

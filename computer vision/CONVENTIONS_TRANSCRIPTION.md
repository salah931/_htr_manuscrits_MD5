# Conventions de transcription

> Contrainte 4 du brief. Ce document fige les choix éditoriaux qui guident la transcription,
> afin que le module NLP (Volet 2) et tout réutilisateur sachent exactement ce que contiennent
> les transcriptions.

## Principe : conventions héritées de CATMuS Medieval

Le modèle est entraîné et évalué sur le corpus **CATMuS Medieval** (cf. `DATA_SOURCES.md`).
Nous n'inventons donc **pas** de nouvelles conventions : la « vérité terrain » suit les règles
de transcription **CATMuS**, et le modèle apprend à les reproduire. CATMuS vise une
transcription **graphématique / semi-diplomatique** (fidèle aux graphèmes du manuscrit, sans
modernisation).

## Niveau de transcription

- **Semi-diplomatique / graphématique** : on reste fidèle à ce qui est écrit, on ne normalise
  pas l'orthographe vers le français moderne.

## Abréviations

- **Conservées telles quelles** (non développées). Les marques d'abréviation médiévales sont
  reproduites : tilde de nasalisation (`õ`, `ẽ`, `ã`), *et* tironien (`⁊`), `ꝯ` (con/com), `p̃`,
  `ml̃t`, etc.
- Le **développement** des abréviations relève du **module NLP (Volet 2)**, pas de la
  reconnaissance d'image.

## Graphies non normalisées

- **u/v** et **i/j** : conservés comme dans la source (pas de distinction moderne imposée).
- **s long (ſ)**, ligatures, variantes graphiques : conservés selon l'encodage CATMuS.
- **Casse** : préservée (majuscules d'origine, lettrines incluses quand transcrites).

## Lacunes et incertitudes

- Comme la sortie est **automatique** (pas de transcription humaine), les incertitudes ne sont
  pas marquées par des caractères éditoriaux (crochets, points) mais par le mécanisme du
  pipeline : chaque ligne porte un **score de confiance** et un flag **`needs_review`**
  (confiance faible ou ligne très courte). Voir le data contract (`dataset_nlp/data_contract.schema.json`).
- Les **lettrines / décorations / marginalia** détectées comme lignes par la segmentation
  produisent souvent un texte court et peu fiable → flaggées `needs_review`.

## Encodage

- **UTF-8** partout (caractères médiévaux et diacritiques combinants conservés).

## Référence

- Règles CATMuS / CREMMA : https://huggingface.co/CATMuS et la documentation HTR-United.

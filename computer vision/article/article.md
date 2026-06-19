# Reconnaissance automatique de manuscrits médiévaux français : un pipeline HTR reproductible de la page brute au jeu de données structuré

**Auteurs :** 
   Salah OUIKENE,
   Koceila Lemdani,
   Skander Hariga,
   Yougarten ezaytouni,
   Akram Zaraba

**Module :** MD5 — Vision par ordinateur (HETIC), Master Data/IA
**Code & données :** dépôt GitHub `htr-catmus-medieval-2026`

---

## Résumé (Abstract)

La transcription manuelle des manuscrits anciens par des paléographes ne passe pas à l'échelle,
d'où l'essor de la reconnaissance automatique de l'écriture manuscrite (HTR). Nous présentons un
**pipeline HTR complet et reproductible** pour le **français médiéval**, de l'image de page brute
jusqu'à un jeu de données JSON structuré et localisé, livrable à un module d'analyse linguistique.
Le pipeline enchaîne un **prétraitement** documentaire (correction d'inclinaison, CLAHE,
binarisation de Sauvola), une **segmentation de lignes** par Kraken BLLA produisant des polygones
au format PAGE XML, et une **reconnaissance** par le modèle TrOCR-base-handwritten **fine-tuné en
LoRA** sur le sous-ensemble français du corpus CATMuS Medieval (56 048 lignes, XIIe–XVIe siècle).
Le fine-tuning fait chuter le *Character Error Rate* (CER) de **82,9 % (modèle de base) à 15,8 %**
sur un jeu de **test scellé** (IC 95 % [15,3 ; 16,3]), soit un gain de 67 points. Le pipeline
exporte, pour chaque ligne, sa transcription, son polygone, un score de confiance et un indicateur
`needs_review`, dans un JSON **validé par un schéma**. Nous discutons les biais de représentation
du corpus (sur-représentation du XIIIe siècle et de l'écriture *Textualis*) et les perspectives
d'amélioration.

**Mots-clés :** HTR, manuscrits médiévaux, TrOCR, LoRA, segmentation, PAGE XML, CER, CATMuS.

---

## 1. Introduction

Les bibliothèques patrimoniales ont massivement numérisé leurs collections, mais **une image n'est
pas un texte** : la recherche plein texte, l'extraction d'entités ou l'analyse statistique
supposent des transcriptions. La transcription manuelle par des paléographes est trop lente et trop
coûteuse pour passer à l'échelle, ce qui motive la **reconnaissance automatique de l'écriture
manuscrite** (*Handwritten Text Recognition*, HTR).

Ce travail constitue le **Volet 1** d'un projet en deux parties : il produit, à partir de
manuscrits numérisés, des transcriptions exploitables par un module d'analyse linguistique (Volet
2). Nous nous concentrons sur le **français médiéval**, un cas difficile (graphies variables,
abréviations, écritures gothiques).

**Contributions :**

1. Un **pipeline HTR de bout en bout reproductible** (prétraitement → segmentation → reconnaissance
   → agrégation → export JSON validé), couvrant toute la chaîne documentaire.
2. Un **modèle TrOCR fine-tuné en LoRA** spécialisé sur le français médiéval, passant de 82,9 % à
   **15,8 % de CER** sur un test scellé.
3. Un **jeu de données de sortie** localisé (polygones PAGE XML), avec scores de confiance et
   marquage des lignes incertaines, validé par un *data contract* JSON.
4. Une **analyse des biais** du corpus et une démarche entièrement reproductible (seeds, scellage
   SHA-256, 51 tests automatisés).

---

## 2. État de l'art

**Architectures HTR.** Deux familles dominent. (i) Les moteurs **CTC** type *Kraken* (CNN+LSTM)
intègrent segmentation et reconnaissance et produisent nativement du PAGE XML, standard de
l'écosystème (eScriptorium, Transkribus). (ii) Les modèles **encodeur-décodeur** type **TrOCR**
(Vision Transformer + décodeur de langage) traitent une image de ligne comme une tâche
*image-to-sequence* et bénéficient d'un fort *a priori* linguistique. Pour spécialiser un grand
modèle à moindre coût, le **fine-tuning par adaptateurs LoRA** (*Low-Rank Adaptation*) n'entraîne
que ~0,3 % des paramètres.

**Segmentation.** La segmentation par **lignes de base** (*baseline*, Kraken BLLA) prédit pour
chaque ligne une baseline et un polygone englobant, et gère l'ordre de lecture multi-colonnes —
indispensable sur les manuscrits.

**Corpus médiévaux.** Les consortiums d'humanités numériques (CREMMA, GalliCorpora, HTRomance) ont
fédéré leurs efforts dans **CATMuS** (*Consistent Approach to Transcribing ManuScripts*), corpus
normalisé de plus de 160 000 lignes couvrant le VIIIe–XVIIe siècle.

**Métriques.** Le **CER** (distance de Levenshtein normalisée par la longueur de référence) est la
métrique principale ; le **WER** (niveau mot) est complémentaire. Les **intervalles de confiance
bootstrap** quantifient l'incertitude d'estimation.

---

## 3. Données

**Corpus.** Nous utilisons **CATMuS Medieval** (HuggingFace `CATMuS/medieval`, licence
**CC-BY-4.0**), restreint au **français** pour rester dans le périmètre du projet. Le sous-ensemble
compte **56 048 lignes**, **86 manuscrits**, couvrant les **XIIe–XVIe siècles**.

**Splits.** Nous **réutilisons les splits officiels** de CATMuS (train 49 201 / validation 2 712 /
test 4 135) plutôt qu'un découpage aléatoire : un split au niveau ligne provoquerait une **fuite de
données** entre pages d'un même manuscrit. Nous vérifions que **aucun manuscrit n'est partagé entre
splits** (cotes disjointes) et **scellons le jeu de test par un hachage SHA-256**
(`dataset_nlp/corpus_manifest.json`) pour garantir la non-contamination.

**Conventions de transcription.** Nous héritons des conventions CATMuS (transcription
semi-diplomatique / graphématique) : les **abréviations médiévales sont conservées** (tilde de
nasalisation, *et* tironien, etc.), sans normalisation u/v ou i/j. Le développement des
abréviations relève du module NLP (Volet 2). Voir `CONVENTIONS_TRANSCRIPTION.md`.

**Biais de représentation (cf. §7).** La distribution est déséquilibrée : le **XIIIe siècle** et
l'écriture **Textualis** (~59 % des lignes d'entraînement) dominent ; le **XIIe siècle** et
l'écriture **Praegothica** n'apparaissent **qu'en test**.

![**Figure 1.** Distribution des lignes par siècle et par split : le déséquilibre (XIIIe dominant) et l'absence du XIIe à l'entraînement apparaissent clairement.](../reports/eda/century.png)

---

## 4. Méthodes

Le pipeline enchaîne six étapes, reliées par des artefacts standard (PAGE XML, JSON).

**4.1 Prétraitement.** Chaîne paramétrable (OpenCV / scikit-image) : correction d'inclinaison par
profil de projection, amélioration du contraste **CLAHE** (canal L), **binarisation adaptative de
Sauvola**, débruitage (filtre médian + ouverture morphologique).

![**Figure 2.** Chaîne de prétraitement appliquée à une page : original → redressé (deskew) → CLAHE → binarisation de Sauvola → débruité.](../reports/preprocessing/voltaire_stages.png)

**4.2 Segmentation.** **Kraken BLLA** (modèle par défaut, Apache-2.0) détecte les lignes et produit
baselines + **polygones**, exportés en **PAGE XML**. Sur une page test à deux colonnes (*Roman de
la Rose*), 108 lignes sont détectées avec gestion correcte de l'ordre de lecture.

**4.3 Reconnaissance.** Le modèle de base est **`microsoft/trocr-base-handwritten`** (MIT). Nous le
**fine-tunons par LoRA** (rang r=8, alpha=16, ~0,3 % de paramètres entraînables) sur **8 000 lignes**
françaises (échantillon mélangé du train), **3 epochs**, batch 8, *learning rate* 5e-4, en
demi-précision (GPU T4). La sélection de modèle se fait par **early-stopping sur le CER de
validation**.

**4.4 Agrégation.** Pour chaque ligne, on calcule un **score de confiance** (moyenne, sur les pas
de génération, de la probabilité softmax maximale) et un indicateur **`needs_review`** (confiance
< 0,5 ou ligne très courte).

**4.5 Export (*data contract*).** Le jeu de sortie est un **JSON validé par un JSON Schema**
(`dataset_nlp/data_contract.schema.json`) : chaque ligne porte `line_id`, `text`, `confidence`,
`polygon`, `baseline`, `needs_review` ; la page porte ses dimensions et le modèle utilisé.

**4.6 Reproductibilité.** Seeds fixés, dépendances figées (`requirements.txt`), données scellées
(SHA-256), **51 tests pytest** (transformations de prétraitement, IoU, schéma JSON, métriques).

---

## 5. Résultats

**5.1 Ligne de base (zéro fine-tuning).** TrOCR-base, sans adaptation, atteint un **CER de 82,9 %**
sur la validation française : le modèle **hallucine de l'anglais** (réf. « Que uos iroie plus
lestoire aloignant » → « A memo from the fore alongside »), car il a été entraîné sur de l'écriture
manuscrite **anglaise moderne**.

**5.2 Fine-tuning.** Le CER de validation chute à **22,3 % après 1 epoch** puis **17,6 % après 3
epochs**.

**5.3 Évaluation finale (test scellé).** Sur **2 000 lignes** du test scellé :

| Métrique | Base | Fine-tuné (test) | Seuil validation |
|----------|------|------------------|------------------|
| **CER** | 82,9 % | **15,8 %** (IC95 [15,3 ; 16,3]) | < 15 % |
| **WER** | 106,7 % | **49,4 %** | < 25 % |

Le fine-tuning LoRA réduit le CER de **67 points** (82,9 → 15,8). Le résultat est **juste au-dessus
du seuil de validation** (15 %), avec un intervalle de confiance serré.

**5.4 Pipeline de bout en bout.** Appliqué à une page entière du *Roman de la Rose* (BnF,
ms. `btv1b6000369q`, **XIVe siècle, gothique Textualis, ancien français**), le pipeline produit un
JSON de 108 lignes localisées ; l'**incipit est correctement transcrit** (« C'est le romans de la
rose / Ou l'art d'amors est toute enclose »). Le taux **`needs_review` est de 30 %**, correspondant
essentiellement aux lettrines et décorations (faible confiance, correctement flaggées).

Ce manuscrit est **représentatif du cœur de notre corpus d'entraînement** (XIVe siècle et écriture
*Textualis* — le profil le plus fréquent, cf. §3 et §7) : la page de démonstration est donc un cas
**en distribution**, ce qui explique la qualité de lecture observée. À l'inverse, le CER global de
**15,8 %** intègre l'ensemble du test scellé, y compris des conditions **hors distribution** (XIIe
siècle, écriture *Praegothica*, absentes de l'entraînement). La performance sur la démonstration ne
doit donc pas être lue comme la performance moyenne du système, mais comme une illustration sur un
**profil favorable et fréquent** ; l'écart entre les deux mesure précisément l'effet de la distance
entre données de test et données d'entraînement.

![**Figure 3.** Page du *Roman de la Rose* après le pipeline complet : 108 lignes détectées et transcrites. Vert = ligne fiable, orange = `needs_review` (lettrines, décorations).](../vis.png){width=55%}

---

## 6. Discussion

**Forces.** Le pipeline est **complet, reproductible et standardisé** (PAGE XML, JSON validé). Le
fine-tuning LoRA démontre un gain spectaculaire à coût modeste (adaptateur de 4,4 Mo).

**Limites.** (i) Le CER de test (15,8 %) reste **au-dessus du seuil d'excellence** ; un entraînement
sur davantage de données (8 000 → 49 000 lignes), un rang LoRA supérieur et des augmentations
devraient le faire passer sous 15 %. (ii) Le **WER élevé (49,4 %)** reflète la dureté du niveau mot
sur du texte abrégé. (iii) Les lignes très larges sont **écrasées en 384×384** par TrOCR. (iv)
L'**IoU de segmentation** n'a pu être chiffré faute de polygones de référence (la fonction
d'évaluation est implémentée).

---

## 7. Biais de représentation et éthique

Le corpus présente des **déséquilibres** qui conditionnent la portée du modèle :

- **Sur-représentation** du XIIIe siècle et de l'écriture *Textualis* (~59 % de l'entraînement) :
  le modèle est meilleur sur ce profil.
- **Conditions hors distribution** : le XIIe siècle et l'écriture *Praegothica* n'apparaissent
  **qu'en test**, ce qui tire mécaniquement le CER de test vers le haut (évaluation de
  généralisation, voulue par CATMuS).
- **Validation étroite** (XIIIe/XVe uniquement) : l'early-stopping est calibré sur un sous-ensemble
  peu représentatif.

Le modèle est **spécialisé français médiéval** et ne doit pas être présenté comme généraliste. Le
marquage `needs_review` permet une **relecture humaine ciblée** (flux de correction eScriptorium).

---

## 8. Conclusion et travaux futurs

Nous avons construit un **pipeline HTR complet et reproductible** pour le français médiéval, divisant
le CER par cinq (82,9 → 15,8 %) grâce à un fine-tuning LoRA léger, et produisant un jeu de données
**localisé et validé** prêt pour l'analyse linguistique (Volet 2). **Travaux futurs :** entraîner
sur l'intégralité du corpus pour franchir le seuil de validation, comparer TrOCR à un Kraken
fine-tuné (test de McNemar), intégrer le flux de correction eScriptorium, et chaîner le module NLP
(normalisation, développement des abréviations, entités nommées).

---

## Références


1. Li, M., Lv, T., Cui, L., et al. (2021). *TrOCR: Transformer-based Optical Character Recognition with Pre-trained Models.* arXiv:2109.10282.
2. Hu, E. J., Shen, Y., Wallis, P., et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.* arXiv:2106.09685.
3. Kiessling, B. (2019). *Kraken — an Universal Text Recognizer for the Humanities.* Digital Humanities Conference (DH2019).
4. Pinche, A., Clérice, T., et al. (2024). *CATMuS Medieval: A Multilingual Large-Scale Cross-Century Dataset in Latin Script for Handwritten Text Recognition.* (HuggingFace : `CATMuS/medieval`).
5. Sauvola, J., & Pietikäinen, M. (2000). *Adaptive document image binarization.* Pattern Recognition, 33(2), 225–236.
6. Pizer, S. M., Amburn, E. P., et al. (1987). *Adaptive Histogram Equalization and Its Variations (CLAHE).* Computer Vision, Graphics, and Image Processing, 39(3), 355–368.
7. Pletschacher, S., & Antonacopoulos, A. (2010). *The PAGE (Page Analysis and Ground-Truth Elements) Format Framework.* ICPR 2010.

Documentation : [kraken.re](https://kraken.re), [escriptorium.fr](https://escriptorium.fr), [htr-united.github.io](https://htr-united.github.io).

## Annexes

- **A. Exemples de transcriptions** (image de ligne + référence + prédiction) — cf. notebook Phase 6.
- **B. Distribution du corpus** (par siècle, écriture, longueur) — `reports/eda/report.md`.
- **C. Data contract** — `dataset_nlp/data_contract.schema.json`.
- **D. Journal d'expériences** — `experiments/journal.jsonl`.

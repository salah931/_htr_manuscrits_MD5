# Rapport d'EDA — corpus CATMuS (français)

- **Lignes totales** : 56,048
- **Manuscrits (cotes)** : 86
- **Mains** : 87
- **Siècles couverts** : [12, 13, 14, 15, 16]

## Effectifs par split
```
split
train         49201
validation     2712
test           4135
```
## Manuscrits par split
```
split
train         65
validation     9
test          12
```
## Contrôle anti-fuite (manuscrits sur >1 split)
✅ aucun chevauchement de cote entre splits.

## Distribution par siècle
```
split    train  validation  test
century                         
12           0           0   291
13       19238         969  1369
14        9339           0   116
15       16473        1743  1749
16        4151           0   610
```
![Siècles](century.png)

## Distribution par type d'écriture
```
split          train  validation  test
script_type                           
Cursiva         7869        1138  1668
Hybrida          271           0     0
Praegothica        0           0   291
Print          10987         321   416
Semihybrida      202         284   275
Semitextualis    722           0     0
Textualis      29150         969  1485
```
![Scripts](script_type.png)

## Longueur des lignes (caractères)
```
count    56048.000000
mean        34.863974
std         10.243429
min          1.000000
25%         28.000000
50%         35.000000
75%         40.000000
max         87.000000
```
![Longueurs](line_length.png)

## Genres
```
split       train  validation  test
genre                              
Narratives  37015        2024  3744
Poetry       2674         370     0
Treatises    9512         318   391
```

## Analyse — biais de représentation (détection automatique)

**Par siècle**
- Présents **uniquement en test** (jamais à l'entraînement) : 12
- Absents de la **validation** (mais présents en test) : 12, 14, 16
- **Sur-représenté** à l'entraînement : 13 (≈ 39.1 % des lignes train)

**Par type d'écriture**
- Présents **uniquement en test** (jamais à l'entraînement) : Praegothica
- Absents de la **validation** (mais présents en test) : Praegothica
- **Sur-représenté** à l'entraînement : Textualis (≈ 59.2 % des lignes train)

> **Conséquences (à discuter dans l'article).** Les conditions présentes uniquement en test
> sont évaluées « hors distribution » — le modèle ne les a jamais vues — ce qui tire
> mécaniquement le CER de test vers le haut ; c'est un choix volontaire de CATMuS pour mesurer
> la généralisation. Une validation étroite calibre mal l'early-stopping (Phase 4), et le fort
> déséquilibre favorise le profil dominant au détriment des écritures rares.
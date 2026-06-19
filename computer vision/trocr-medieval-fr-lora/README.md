---
license: mit
base_model: microsoft/trocr-base-handwritten
library_name: peft
pipeline_tag: image-to-text
language:
- fr
tags:
- htr
- handwritten-text-recognition
- medieval
- trocr
- lora
- french
datasets:
- CATMuS/medieval
metrics:
- cer
- wer
---

# TrOCR Medieval French — adaptateur LoRA

Adaptateur **LoRA** pour la **reconnaissance d'écriture manuscrite (HTR)** du **français médiéval**,
appliqué sur [`microsoft/trocr-base-handwritten`](https://huggingface.co/microsoft/trocr-base-handwritten).
Réalisé dans le cadre du projet MD5 — module « Vision par ordinateur » (HETIC).

## Résultats

| Métrique | Baseline (TrOCR brut) | **Fine-tuné (test scellé)** |
|----------|-----------------------|------------------------------|
| CER | 82,9 % | **15,8 %** (IC95 15,3–16,3) |
| WER | 106,7 % | **49,4 %** |

Évalué sur 2 000 lignes du split **test** de CATMuS Medieval (français), jamais vues à l'entraînement
(manuscrits disjoints, test scellé par SHA-256). Le fine-tuning réduit le CER de **67 points**.

## Données & entraînement

- **Corpus** : sous-ensemble **français** de [CATMuS Medieval](https://huggingface.co/datasets/CATMuS/medieval) (XIIe–XVIe siècle).
- **LoRA** : r = 8, alpha = 16 (~0,3 % des paramètres entraînés).
- 8 000 lignes, 3 epochs, batch 8, learning rate 5e-4, demi-précision, early-stopping sur le CER de validation.

## Utilisation

```python
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from peft import PeftModel
from PIL import Image

processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
base = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")
model = PeftModel.from_pretrained(base, "salahouikene/trocr-medieval-fr-lora").eval()

image = Image.open("ligne.png").convert("RGB")          # une IMAGE DE LIGNE (pas une page entière)
pixel_values = processor(images=image, return_tensors="pt").pixel_values
ids = model.generate(pixel_values, max_new_tokens=96)
print(processor.batch_decode(ids, skip_special_tokens=True)[0])
```

## Limitations & biais

- **Spécialisé français médiéval** (écriture *Textualis* dominante) ; pas un modèle généraliste.
- Conditions **hors distribution** (XIIe siècle, écriture *Praegothica*) moins bien reconnues.
- Les lignes très larges sont écrasées en 384×384 par TrOCR.
- Score de confiance **non calibré**.

## Licence

MIT (comme le modèle de base TrOCR).

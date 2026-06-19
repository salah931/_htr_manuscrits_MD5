# Notebooks

Test interactif de chaque phase. Les notebooks **locaux** utilisent le kernel
**Python (HTR .venv)** ; le notebook **Colab** s'exécute sur Google Colab (GPU).

| Notebook | Phase | Où | Rôle |
|----------|-------|-----|------|
| `phase2_preprocessing.ipynb` | 2 | local | Visualiser le prétraitement (deskew, CLAHE, Sauvola, débruitage) |
| `phase3a_metrics.ipynb` | 3a | local | CER/WER + comparaison de 4 LLM sur la page Voltaire |
| `phase3b_trocr_baseline_colab.ipynb` | 3b | **Colab** | Baseline TrOCR (zéro fine-tuning) → CER de référence (82,9 %) |
| `phase4_trocr_finetune_lora_colab.ipynb` | 4 | **Colab** | Fine-tuning TrOCR + LoRA → adaptateur + CER fine-tuné (17,6 %) |
| `phase5b_kraken_segmentation_colab.ipynb` | 5b | **Colab** | Segmentation Kraken BLLA → polygones + PAGE XML |
| `phase6_pipeline_colab.ipynb` | 6 | **Colab** | Réutilise `segmentation.xml` (5b) + adaptateur → TrOCR → PAGE XML transcrit + JSON |
| `phase8_eval_test_colab.ipynb` | 8 | **Colab** | Évaluation finale sur le test scellé → CER/WER + IC bootstrap |

Convention : chaque notebook local commence par `fixer_seeds(42)`. La validation
**automatique** des phases reste `uv run pytest`.

## Lancer un notebook local

```bash
uv run jupyter lab        # ou ouvrir le .ipynb dans VS Code (kernel : Python (HTR .venv))
```

## Lancer le notebook Colab (Phase 3b)

1. Aller sur https://colab.research.google.com → `File → Upload notebook` →
   choisir `phase3b_trocr_baseline_colab.ipynb`.
2. `Runtime → Change runtime type → T4 GPU`.
3. `Runtime → Run all`.
4. Relever le **CER baseline** affiché en section 3.

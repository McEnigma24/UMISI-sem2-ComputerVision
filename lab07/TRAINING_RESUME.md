# Lab07 — stan treningu i wznowienie

Zatrzymano ręcznie (2026-11-28). Przed kolejnym treningiem: `python prepare_data.py` jeśli brak `data/cache/`.

## Co jest gotowe

| Etap | Status |
|------|--------|
| `prepare_data.py` → `data/cache/` | gotowe (20 nagrań, 64×64) |
| `check_dataloader.py` | OK, 0 mismatch vs oryginał |
| **c3d** trening | **ukończony** — `models/c3d_best.pt`, `results/c3d/` |
| **cnnlstm** | **ukończony** — `models/cnnlstm_best.pt`, test acc ≈ 0,741 |
| **cnntransformer** | **ukończony** — `models/cnntransformer_best.pt`, test acc ≈ 0,734 |
| `evaluate.py` | do uruchomienia (`python evaluate.py`) |
| `sprawozdanie.md` / PDF / zip | do zrobienia po pełnym treningu |

### Wynik C3D (test, okna)

- accuracy ≈ **0,808**, macro-F1 ≈ **0,787** (`results/c3d/test_metrics.json`)

## Wznów trening pozostałych modeli

```bash
cd lab07
source .venv/bin/activate

# CNN + BiLSTM (od zera, z checkpointami co epokę)
python train.py --model cnnlstm --epochs 12 --batch-size 96

# Transformer
python train.py --model cnntransformer --epochs 12 --batch-size 96

# Wznowienie po przerwaniu (ładuje models/checkpoints/<model>/latest.pt)
python train.py --model cnnlstm --epochs 12 --batch-size 96 --resume auto

# Ewaluacja + wideo po wszystkich trzech
python evaluate.py --window 11
```

## Checkpointy (od tej wersji `train.py`)

- `models/checkpoints/<model>/epoch_NNN.pt` — pełny stan po każdej epoce (model, optimizer, scheduler, epoka, val_acc, krzywe loss)
- `models/checkpoints/<model>/latest.pt` — ostatnia epoka (do `--resume auto`)
- `models/checkpoints/<model>/best.pt` — najlepsza walidacja w biegu
- `models/<model>_best.pt` — kopia wag do inferencji (`evaluate.py`)
- `models/checkpoints/<model>/training_state.json` — metadane + historia loss

**Uwaga:** `c3d_best.pt` z pierwszego przebiegu to tylko `state_dict` (bez optimizera). Kolejne uruchomienia zapisują pełne checkpointy.
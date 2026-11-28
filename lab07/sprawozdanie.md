---
geometry: margin=2.5cm
header-includes:
  - \usepackage{float}
  - \floatplacement{figure}{H}
  - \usepackage{caption}
  - \captionsetup{labelformat=empty}
  - \renewcommand{\figurename}{Rysunek}
  - \renewcommand{\tablename}{Tabela}
---

# Sprawozdanie – Laboratorium 7: rozpoznawanie akcji na maskach binarnych

**Autor:** Wojciech Maćkowiak  
**Data zajęć:** 23.11.2026

## 1. Cel ćwiczenia

Wytrenowanie sieci do klasyfikacji akcji na sekwencjach binarnych masek sylwetki (moving window), ewaluacja na poziomie okien, klatek i segmentów oraz porównanie trzech architektur z listy w zadaniu.

## 2. Dane i dataloader

- `label.zip` + `mask_025.zip` / `mask_025_.zip` — 20 nagrań, etykieta klatkowa 0–16 (tło + 16 akcji).
- [mask_dataloader.py](mask_dataloader.py): okno 11 klatek, overlap 0.5 (krok 5), etykieta okna przez głosowanie.
- Podział po osobie (`get_person_splits`, seed 42): brak przecieku między train/test (`results/dataloader_check.txt`, zgodność 0 mismatch z cache).
- [prepare_data.py](prepare_data.py): letterbox **64×64** (zachowanie proporcji), cache w `data/cache/` — odtwarzalny skryptem.

![Przykładowe maski](figures/mask_examples.png)

## 3. Modele

Wejście: `(B, 1, 11, 64, 64)`. 17 klas.

| Model | Opis |
|---|---|
| **C3DLite** | Conv3d × 4 + global pooling |
| **CNNLSTM** | CNN 2D na klatkę + BiLSTM |
| **CNNTransformer** | CNN 2D + TransformerEncoder (2 warstwy) |

Trening: AdamW, cosine LR, ważona `CrossEntropy`, AMP, overlap treningowy 0.75, ewaluacja 0.5, 12 epok, batch 96. Checkpointy: `models/checkpoints/<model>/` (`train.py --resume auto`).

## 4. Wyniki (zbiór testowy, osoby 008, 010, 015, 018)

| Model | Acc okien | macro-F1 | Acc klatek | Acc segmentów |
|---|---:|---:|---:|---:|
| C3D | **80,8%** | **78,7%** | **82,1%** | 84,7% |
| CNN-LSTM | 74,1% | 71,7% | 76,3% | **86,0%** |
| CNN-Transformer | 73,4% | 72,0% | 75,4% | 86,5% |

Macierze pomyłek i krzywe uczenia: `results/<model>/`. Osie czasu (predykcja klatkowa): `results/eval/timeline_*.png`, wideo `results/videos/007_wf30trd1_pred.mp4`.

## 5. Wnioski

1. **C3D** najlepszy na klasyfikacji okien i klatek na tej rozdzielczości.
2. LSTM/Transformer lepsze na **segmentach** (głosowanie w czasie), mimo gorszej jakości pojedynczego okna.
3. Klasa 0 (tło) dominuje w rozkładzie — raportowano macro-F1 oraz metryki bez tła w `results/summary.json`.
4. Cache masek nie jest w archiwum zip (odtwarzalny przez `prepare_data.py`); wagi `.pt` lokalnie w `models/` (poza `--small` zip).

## 6. Uruchomienie

```bash
cd lab07 && uv venv .venv --python 3.13
uv pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple
python prepare_data.py
python train.py --model c3d --epochs 12 --batch-size 96
python evaluate.py
```
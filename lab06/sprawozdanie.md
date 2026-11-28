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

# Sprawozdanie – Laboratorium 6: STSA-Net — rozpoznawanie akcji na szkieletach

**Autor:** Wojciech Maćkowiak  
**Data zajęć:** 16.11.2026

## 1. Cel ćwiczenia

Celem było uzupełnienie architektury **STSA-Net** (Spatial-Temporal Self-Attention) z załącznika prowadzącego, trening klasyfikacji 16 akcji na szkieletach COCO-17 z archiwum **RB_students_CV_2026**, porównanie ze **ST-GCN** (lab05) oraz inferencja ciągła (oś czasu + demo na wideo `007_wf30trd1.avi`).

## 2. Metoda STSA-Net

W przeciwieństwie do ST-GCN (graf + konwolucja czasowa) model stosuje:

1. **Spatial MHA** — na każdej klatce osobno: stawy jako sekwencja tokenów (relacje kończyn w klatce).
2. **Temporal MHA** — dla każdego stawu osobno: ewolucja w czasie.
3. **FFN + LayerNorm**, pozycje uczone (`pos_time`, `pos_joint`), global average pooling, klasyfikator liniowy.

Implementacja: [stsanet.py](stsanet.py) ($T{=}64$, $J{=}17$, $D{=}2$, $H{=}128$, 2 bloki, 8 głów).

## 3. Analiza załącznika `STSANet.py`

Plik oryginalny zawiera wyłącznie klasy bloków bez importów, stałych, treningu i danych (`results/original_gaps.txt`). Smoke test uzupełnionego modułu: wejście `(B,T,J,D)` → wyjście `(B,C)$.

## 4. Dane RB_students_CV_2026

Archiwum [task_info/RB_students_CV_2026.zip](task_info/RB_students_CV_2026.zip):

| Element | Liczba |
|---|---|
| Nagrania (pary label + pose CSV) | 22 |
| Unikalne osoby (prefiks NNN) | 20 |
| Segmenty akcji po resamplingu do T=64 | **2292** |
| Klasy akcji | 16 (+ tło `-001` w etykietach klatek) |

Przetwarzanie jak w lab05: normalizacja względem tułowia, `prepare_data.py` → `data/yolo_segments.npz`, `data/yolo_full/`.

## 5. Trening

Protokół: AdamW, cosine LR, augmentacje geometryczne, ważona `CrossEntropy`, **GroupKFold (k=5)** po osobie, 35 epok, batch 64.

| Model | Accuracy (średnia ± std) | macro-F1 (fold 0) |
|---|---|---|
| **STSA-Net** | **95,24 ± 2,70%** | 0,976 |
| ST-GCN (baseline) | 95,53 ± 1,37% | 0,951 |

Na rozszerzonym zbiorze RB oba modele są porównywalne; ST-GCN ma nieco wyższą średnią acc przy mniejszym rozstrzale, STSA-Net wyższy macro-F1 w fold 0. Dla kontekstu: ST-GCN na starszym ZIP lab05 (19 osób) dawał ~94,8%.

Wykresy: `results/stsanet/learning_curve.png`, `results/stsanet/confusion_fold0.png`, `results/stsanet/spatial_attn_sample.png`.

## 6. Inferencja

- **Oś czasu** (`007_wf30trd1`): okno 64, krok 8 — `results/infer/timeline_007_wf30trd1.png`.
- **Demo AVI**: szkielet z CSV YOLO + etykieta STSA na klatkach z `007_wf30trd1.avi` — `results/videos/007_wf30trd1_stsanet_demo.mp4`.

## 7. Uruchomienie

```bash
cd lab06
uv venv .venv --python 3.13
uv pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple
python prepare_data.py
python analyze_original.py
python train.py --model stsanet
python train.py --model stgcn
python infer_video.py --mode timeline --stem 007_wf30trd1
python infer_video.py --mode avi_demo --stem 007_wf30trd1
```

## 8. Wnioski

1. Uzupełnienie załącznika prowadzącego do pełnego pipeline’u (dane → trening → inferencja) jest konieczne do sensownych wyników.
2. **Self-attention** przestrzenno-czasowa radzi sobie na poziomie zbliżonym do ST-GCN na tym samym zbiorze RB; wybór metody może zależeć od interpretowalności (mapy uwagi) vs koszt obliczeń MHA.
3. Rozszerzenie o 2 nagrania zwiększa liczbę segmentów względem lab05; porównanie między labami należy traktować jako orientacyjne (różne ZIP-y).
4. Demo AVI pokazuje spójność CSV–wideo w archiwum; bez douczenia na nowej kamerze nie oceniamy semantyki klas na innych źródłach.
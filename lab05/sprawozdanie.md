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

# Sprawozdanie – Laboratorium 5: rozpoznawanie akcji na szkieletach (ST-GCN)

**Autor:** Wojciech Maćkowiak  
**Data zajęć:** 09.11.2026

## 1. Cel ćwiczenia

Celem było przeanalizowanie skryptu prowadzącego ze ST-GCN, poprawienie go pod klasyfikację sekwencji szkieletowych, zaimplementowanie klasycznego ST-GCN w PyTorch, trening na danych syntetycznych (toy) i rzeczywistych szkieletach z YOLO-Pose (16 akcji), oraz przygotowanie pipeline’u MediaPipe zapisującego keypointy w tym samym formacie co załącznik.

## 2. Analiza oryginalnego skryptu (`st-gcn_act_rec_01.py`)

| Problem | Skutek |
|---|---|
| Dane `torch.randn`, etykieta przypisana do klatki, nie sekwencji | Model nie uczy się ruchu |
| `forward` na jednej klatce + `repeat` w czasie | Konwolucja czasowa nie widzi dynamiki |
| Błędne kształty tensorów (`unsqueeze(3)`, kernel `(3,1)`) | Mieszanie wymiarów stawów i czasu |
| Trening/test tylko na `data_frames[0]` | Fałszywe 100% accuracy (log: `results/original_script_log.txt`) |
| Graf cykliczny 6→0 (nadgarstek–miednica) | Nieadekwatna topologia ciała |

Poprawiona wersja z `torch_geometric` (`st-gcn_act_rec_02_pyg.py`): graf nieskierowany, GCN na każdej klatce, konwolucja 1D w czasie, loss na etykiecie całej sekwencji — na toy (T=50, podzbiór) **acc = 1,00** (`results/pyg_toy_log.txt`).

## 3. Architektura i graf

Implementacja: `stgcn.py` (graf + TCN 9×1, kanały 64→256), `graph.py` (partycja spatial, K=3). Dla porównania baseline `SkeletonGRU` (`stgcn.py`).

![Grafy szkieletów](figures/skeleton_graphs.png)

## 4. Dane

- **Toy:** `train`/`test` po 150 sekwencji (3 klasy × 50), kształt `[N, 2, 100, 7]` — `prepare_data.py` → `data/toy_*.npz`.
- **YOLO:** `yolo_data_csv.zip` — 20 nagrań, COCO-17, segmenty akcji `0001`–`0016` (tło `-001`). Po wycięciu i resamplingu do T=64: **2079** segmentów, 19 osób — `data/yolo_segments.npz`.
- **Normalizacja:** środek w połowie bioder, skala = długość tułowia (barki–biodra).

## 5. Trening (`train.py`)

Parametry: AdamW, cosine LR, augmentacje (obrót, skala, szum, przesunięcie czasowe), ważona `CrossEntropy`. YOLO: **GroupKFold (k=5)** po identyfikatorze osoby z prefiksu pliku.

### 5.1 Toy (ST-GCN, walidacja 60 seq.)

- Accuracy / macro-F1: **1,00** (rys. krzywej: `results/toy_stgcn/learning_curve.png`).

### 5.2 YOLO (segmenty, T=64)

| Model | Accuracy (średnia ± std, 5-fold) |
|---|---|
| ST-GCN | **94,79 ± 1,49%** |
| BiGRU | 92,08 ± 2,56% |

Macierz pomyłek (fold 0): `results/yolo_stgcn/confusion_fold0.png`.

## 6. Rozpoznawanie ciągłe

`infer_video.py --mode yolo_timeline`: okno 64 klatek, krok 8, model `models/yolo_stgcn_fold0.pt`, osoba testowa pid=19. Oś czasu predykcja vs etykiety klatek: `results/infer/timeline_pid19.png`.

## 7. MediaPipe

`extract_mediapipe.py` — PoseLandmarker (VIDEO), zapis CSV jak w załączniku (`frame_number,landmark,x,y,z`). Na `lab03/cam0_short.avi` (350 klatek): `data/mediapipe_csv/cam0_short_coco17.csv`.

`infer_video.py --mode mediapipe_demo` — nakładka akcji na wideo: `results/videos/cam0_short_stgcn.mp4`. **Uwaga:** model uczył się na domenie YOLO; na fish-eye z lab03 klasy są tylko ilustracją działania pipeline’u (brak etykiet GT).

## 8. Środowisko i uruchomienie

```bash
cd lab05
uv venv .venv --python 3.13
uv pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cu126 --extra-index-url https://pypi.org/simple
python prepare_data.py
python train.py --dataset toy --model stgcn
python train.py --dataset yolo --model stgcn --epochs 35
python extract_mediapipe.py ../lab03/cam0_short.avi
python infer_video.py --mode yolo_timeline
```

## 9. Wnioski

1. Oryginalny skrypt demonstruje API PyG, ale **nie implementuje** ST-GCN w sensie sekwencji czasowej.
2. Klasyczny ST-GCN na znormalizowanych szkieletach YOLO osiąga ~**95%** accuracy przy podziale po osobach — wyraźnie lepiej niż BiGRU (~92%).
3. Nierównowaga klas (akcja 0001 dominuje w liczbie segmentów) wymaga ważonej straty; nazw semantycznych brak w metadanych.
4. MediaPipe + ten sam format CSV pozwala podłączyć wytrenowany model do nowych nagrań; transfer na inną kamerę wymagałby douczenia lub ponownej kalibracji domeny.
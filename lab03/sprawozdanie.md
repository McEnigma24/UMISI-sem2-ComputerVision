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

# Sprawozdanie – Laboratorium 3: estymacja pozy na obrazach fish-eye i panoramicznych

**Autor:** Wojciech Maćkowiak  
**Data zajęć:** 26.10.2026

## 1. Cel ćwiczenia

Miałem wyznaczyć pozę ludzi na trzech sekwencjach wideo (szerokokątna kamera, fish-eye w suficie, panorama 360°) przy użyciu YOLO-Pose i MediaPipe, zapisać keypoints do CSV/JSON pod dalsze ST-GCN, sprawdzić anonimizację twarzy z punktów kluczowych i przygotować nagrania demonstracyjne.

## 2. Dane wejściowe

Każdy plik ma 1098 klatek przy 15 FPS (~73 s):

| Plik | Rozdzielczość | Uwagi |
|---|---|---|
| `cam0_short.avi` | 2028$\times$1520 | kamera nisko, ludzie stoją pionowo |
| `cam1_short.avi` | 2028$\times$1520 | okrągły fish-eye w sufit, osoby na obwodzie koła |
| `panorama_short.avi` | 4056$\times$890 | panorama pozioma, małe sylwetki, zawijanie na styku krawędzi |

Na nagraniach twarze były już zasłonięte (worki/maski), więc oceniałem głównie jakość masek z keypoints, a nie rozpoznawanie twarzy.

## 3. Metody

### 3.1. Detektory

- **YOLO26m-pose** (Ultralytics, GPU GTX 1660 SUPER, WSL2).
- **MediaPipe Pose Landmarker heavy** (BlazePose 33 punkty, CPU XNNPACK).

Dla MediaPipe zapisuję CSV/JSON w COCO-17 (mapowanie z 33 punktów) oraz osobny JSON z natywnym układem BlazePose (`*_blaze33.json`).

### 3.2. Tryby obrazu

- **raw** – inferencja na oryginalnym kadrze.
- **proc** – przetwarzanie geometryczne:
  - `cam0`: większe `imgsz` (1280),
  - `cam1`: 8 sektorów po 45°, obrót tak, by fragment obwodu znalazł się na dole kadru, detekcja w wycinku i mapowanie keypoints z powrotem,
  - `panorama`: zawinięcie krawędzi (~10\%) i nakładające się kafelki (~1400 px).

### 3.3. Śledzenie ID

Oba backendy łączę z prostym trackerem (IoU ramek + odległość środków, `max_age=15`), żeby w CSV/JSON były stabilne `track_id` pod ST-GCN.

### 3.4. Skrypty

| Plik | Rola |
|---|---|
| `pose_common.py` | detektory, geometria, tracker, zapis CSV/JSON, rysowanie |
| `pose_estimation.py` | główny pipeline (12 przebiegów) |
| `anonymize.py` | rozmycie głowy z keypoints |
| `analyze_results.py` | wykresy i `summary.csv` |
| `render_demo_videos.py` | wideo z zapisanych keypoints |
| `build_manual_grid.py` / `seed_manual_counts.py` | siatki i ręczna liczba osób co 30 klatek |

Środowisko: `lab03/.venv` (Python 3.13, PyTorch cu126), `requirements.txt`.

## 4. Format keypoints

CSV (jeden wiersz = jedna osoba w klatce): `frame`, `time_s`, `track_id`, `score`, bbox, potem dla każdego stawu `*_x`, `*_y`, `*_c` w pikselach.

JSON (styl pod ST-GCN): metadane wideo + lista klatek z `skeleton[].pose` (współrzędne znormalizowane 0–1) i `score`.

Pliki w `results/keypoints/` (np. `cam0_yolo_proc.csv`, `panorama_mediapipe_proc_blaze33.json`).

## 5. Wyniki estymacji

### 5.1. Średnia liczba osób na klatkę i FPS (cała sekwencja)

| Wideo | Backend | raw (osób / FPS) | proc (osób / FPS) |
|---|---|---|---|
| cam0 | YOLO | 1,60 / 36,9 | 1,61 / 13,5 |
| cam0 | MediaPipe | 1,00 / 17,5 | 1,00 / 17,6 |
| cam1 | YOLO | 0,86 / 35,3 | 0,72 / 1,9 |
| cam1 | MediaPipe | 0,39 / 29,3 | 0,42 / 1,6 |
| panorama | YOLO | 4,68 / 42,2 | 6,39 / 3,0 |
| panorama | MediaPipe | 0,38 / 26,8 | 3,29 / 3,6 |

Na **cam0** oba tryby są podobne – geometria nie jest ekstremalna. Na **cam1** surowy obraz daje więcej detekcji niż sektory (osoby są obrócone względem modeli uczonych na „głową do góry”), ale proc poprawia orientację lokalnie kosztem czasu (8$\times$ inferencji na klatkę). Na **panoramie** tryb proc mocno podnosi recall (kafelki + zawijanie); YOLO w proc liczy więcej osób niż ręczna średnia (~5), więc część to duplikaty na stykach kafelków mimo NMS.

### 5.2. Pewność stawów (tryb proc)

MediaPipe na cam0 i panoramie ma wyższą średnią pewność (~0,81) niż YOLO (~0,66–0,69). Na fish-eye oba modele spadają (~0,58–0,70).

### 5.3. Liczba tracków

Najwięcej fragmentacji ID na panoramie proc (YOLO: 344 tracków, MediaPipe: 405) – małe postacie i zawijanie utrudniają stabilne ID. Na cam0/cam1 tracków jest kilkadziesiąt–kilkadziesiąt.

### 5.4. Porównanie z ręcznym zliczeniem (co 30. klatki, tryb proc)

Średni błąd bezwzględny liczby osób (|pred − GT|):

| Wideo | YOLO | MediaPipe |
|---|---:|---:|
| cam0 | 1,43 | 1,92 |
| cam1 | 2,19 | 2,51 |
| panorama | 1,51 | 1,92 |

YOLO lepiej trzyma liczebność na cam0; na panoramie MediaPipe proc jest bliżej ręcznych etykiet, ale oba modele zawyżają lub zaniżają w zależności od klatki.

![Liczba osób w czasie](figures/people_over_time.png){width=95%}

![Raw vs proc](figures/raw_vs_proc.png){width=75%}

![FPS](figures/fps_compare.png){width=95%}

![Pewność stawów](figures/joint_conf_proc.png){width=85%}

![Przykład cam0](figures/example_cam0_f600_yolo_proc.jpg){width=92%}

![Przykład cam1](figures/example_cam1_f600_yolo_proc.jpg){width=92%}

![Przykład panorama](figures/example_panorama_f600_yolo_proc.jpg){width=92%}

Siatki do ręcznej oceny: `figures/manual_grids/`. Porównanie raw/proc na fish-eye: `results/videos/cam1_yolo_raw_vs_proc.mp4`.

## 6. Anonimizacja

Skrypt `anonymize.py` buduje elipsę głowy trzema regułami: (1) punkty twarzy, (2) barki + kierunek od bioder, (3) górne 20\% bbox (na cam1 z orientacją promieniową). Stosuję rozmycie Gaussa; maskę trzymam kilka klatek po zniknięciu detekcji (`track_id`).

| Wideo | Źródło KP | reguła face | barki | bbox |
|---|---|---:|---:|---:|
| cam0 | YOLO proc | 1203 | 237 | 325 |
| cam0 | MP proc | 1084 | 11 | 0 |
| cam1 | YOLO proc | 543 | 152 | 93 |
| cam1 | MP proc | 458 | 1 | 0 |
| panorama | YOLO proc | 5967 | 528 | 517 |
| panorama | MP proc | 3573 | 29 | 8 |

MediaPipe częściej ma punkty twarzy (nawet przy zasłoniętych buziach – stabilne oczy/uszy w modelu). YOLO na panoramie częściej schodzi do reguły bbox. Same keypoints bez wideo już nie niosą pikseli twarzy, ale sylwetka i ubiór nadal identyfikują – to ograniczenie pod RODO.

![Anonimizacja cam0](figures/anon_cam0_f600.jpg){width=92%}

Wideo: `results/videos/*_anon_*.mp4`.

## 7. Wnioski pod ST-GCN

Do kolejnego etapu (ST-GCN / kolizje) najbardziej nadają się **YOLO proc na panoramie** i **MediaPipe proc na cam0** – dobra gęstość punktów i rozsądna pewność. Fish-eye (cam1) wymaga proc lub dalszej kalibracji; bez niej modele gubią nogi/głowę. JSON w `results/keypoints/` można ładować bez ponownej inferencji.

Benchmark rozmiarów (co 10. klatkę): na wszystkich wideo wybrałem **YOLO26m** i **MediaPipe heavy** jako kompromis jakość/czas.

## 8. Literatura

1. Ultralytics YOLO26 documentation.  
2. Google MediaPipe Pose Landmarker.  
3. Cao et al., OpenPose / ST-GCN – skeleton-based action recognition.  
4. Yan et al., Spatial Temporal Graph Convolutional Networks for skeleton-based action recognition.

## 9. Załącznik – pliki wynikowe

- Keypoints: `results/keypoints/*.csv`, `*.json`, `*_blaze33.json`  
- Statystyki: `results/stats/*.json`, `results/summary.csv`  
- Wideo: `results/videos/*_proc.mp4`, `cam1_yolo_raw_vs_proc.mp4`, pliki anonimizacji  
- Wykresy: `figures/`  

Pełne skrypty w katalogu `lab03/` (poza `.venv` i wagami w `models/`).

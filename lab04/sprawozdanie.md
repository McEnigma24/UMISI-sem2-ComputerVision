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

# Sprawozdanie – Laboratorium 4: kalibracja obiektywu fisheye na kamerze zdarzeniowej Prophesee EVK4

**Autor:** Wojciech Maćkowiak  
**Data zajęć:** 02.11.2026

## 1. Cel ćwiczenia

Celem było przygotowanie reprezentatywnych klatek z nagrania zajęć, półautomatyczne oznaczenie rogów wewnętrznych szachownicy, estymacja parametrów modelu **KB4** (`cv2.fisheye.calibrate`), wygenerowanie panoramy cylindrycznej (LUT 185°×105°) oraz porównanie z danymi archiwalnymi (26.10 i 02.11).

## 2. Sprzęt i model

| Element | Parametr |
|---|---|
| Kamera | Prophesee EVK4 HD (Sony IMX636, 1280×720) |
| Obiektyw | Fujinon FE185C057HA-1, F-Theta, f = 1.8 mm, 185° |
| Szachownica (zajęcia) | 8×8 pól → 7×7 rogów wewnętrznych, przyjęty bok **4 cm** (skala Z; na K, D i RMS w px nie wpływa) |
| Szachownica (archiwum 26.10) | 8×6 rogów wewnętrznych (instrukcja PDF) |

Nominalna ogniskowa w pikselach: $f_x \approx f_y \approx 1.8/0.00486 \approx 370.37$ px, środek $(640, 360)$.

## 3. Dane

- `output_sequence.mp4` – 289 klatek 1280×720, widok Metavision (nakładka w lewym górnym rogu maskowana przy detekcji).
- `data/_calib/` – 24 klatki EVK4 z 26.10 (obraz zdarzeniowy po binaryzacji).
- `data/calib_evk4_d435/` – 5 serii z 02.11 (EVK4 + ujęcia z monitora / tablicy papierowej).
- Skrypty prowadzącego: `annotate_event.py`, `calibrate_event.py`, `calibrate_event.pdf`.

Środowisko: `lab04/.venv` (Python 3.13, OpenCV 4.14, NumPy, Matplotlib, SciPy). Pliki w `.gitignore`: `.venv`, `data/`, `*.mp4`.

## 4. Wybór klatek z zajęć

Skrypt `select_frames.py`:

1. Maskowanie nakładki (0–72 px, 0–480 px).
2. Metryki: ostrość (wariancja Laplace’a) i gęstość zdarzeń; odrzucenie kadrów „pełnoekranowych” (density > 0.94 i area > 300000).
3. Lokalizacja tablicy (minAreaRect) i dobór **18 klatek** farthest-point w przestrzeni $(c_x, c_y, \sqrt{area}, kąt, ostrość, gęstość)$.

Wynik: `imgs/frame_*.jpg`, meta `results/selection.json`, podgląd `figures/selected_frames.png`.

## 5. Etykietowanie rogów

`label_corners.py` + `fisheye_common.py`:

1. Wybór kandydata konturu (kilka progów + przeszukiwanie okien 280×280).
2. Homografia z 8×8 pól zewnętrznych na 7×7 punktów wewnętrznych.
3. Dopasowanie wielomianów stopnia 2 wzdłuż linii siatki na pasmach zdarzeń + snap do maksimum gradientu.
4. Zapis `csv/*.csv` (format jak w `annotate_event.py`) i nakładki `figures/labels/`.

**Uwaga:** `findChessboardCornersSB` na surowych klatek z zajęć praktycznie nie działa (obramowanie pól zamiast wypełnienia). Dla gęstszych ujęć z 02.11 użyłem `auto_corners.py` (SB + `cornerSubPix`).

Na 18 wybranych klatkach: **14 poprawnie oznaczonych**, 4 odrzucone (brak stabilnego konturu). Korekta ręczna: `annotate_event.py --img frame_XXXXX.jpg` (wzorzec 8×6 w skrypcie prowadzącego; dla naszych CSV 7×7 punkty są już w `csv/`).

## 6. Kalibracja fisheye (główny wynik – wideo z zajęć)

`calibrate_fisheye.py`:

- Wczytanie CSV, `cv2.fisheye.calibrate` (flagi jak w skrypcie prowadzącego).
- Odrzucanie widoków z błędem > 2× mediana (min. 5 widoków).
- **Dodatkowa optymalizacja SciPy** (`soft_l1`) gdy RMS > 0.5 px – wspólne K, D i pozy planarnych tablic.

| Wielkość | Wartość |
|---|---|
| Liczba widoków po filtrze | 12 |
| **RMS (globalny)** | **7.26 px** |
| $f_x$ | 378.10 px |
| $f_y$ | 368.91 px |
| $c_x$, $c_y$ | 643.30, 362.99 |
| $k_1\ldots k_4$ | −0.0110, 0.0050, 0.0052, −0.0032 |

**Cel z instrukcji (RMS ≤ 0.5 px)** nie został osiągnięty – głównie z powodu ograniczonej dokładności półautomatycznych punktów na obrazach zdarzeniowych (linie krzywe w fisheye, rozmycie ruchem, czasem zły kontur – np. ramię zamiast tablicy). Najlepsze pojedyncze widoki miały RMS widoku ok. 12–13 px (`frame_00089`, `frame_00098`).

Zapis: `results/lab_video/` (`K_calibrated.npy`, `D_calibrated.npy`, `map_pan_*.npy`, `calib.json`).

Histogram błędów punktowych: `figures/compare/lab_video_err_hist.png`.

## 7. Panorama i rektyfikacja

`make_panorama.py` – LUT cylindryczna + `fisheye.initUndistortRectifyMap` (balance = 0):

- Porównania: `figures/panorama/frame_*_{raw,panorama,undist,compare}.jpg` (8 klatek).
- Sekwencja panoramy: `results/videos/panorama_sequence.mp4`.

Przykładowy układ trójki (surowy | panorama | undistort):

![](figures/panorama/frame_00128_compare.jpg)

## 8. Porównanie zestawów

`compare_calibrations.py`:

| Zestaw | Uwagi | RMS [px] |
|---|---|---|
| Wideo zajęć (7×7) | główny wynik, SciPy refine | 7.26 |
| Archiwum 26.10 (8×6) | półautomatyczne CSV – `fisheye.calibrate` nie zbiegł się (InitExtrinsics) | — |
| EVK4 monitor (SB, 3 widoki) | tablica papierowa w centrum kadru; duży błąd przy wymuszeniu modelu fisheye | 180.51 |
| D435 (pinhole) | 3 duże PNG z `calib_evk4_d435` | 2.19 |

Wykres $r(\theta)$ względem idealnego $f\cdot\theta$: `figures/compare/r_theta.png`.

Dla ujęć centralnych model **pinhole** daje sensowne dopasowanie (RMS $\approx$ 2.2 px), natomiast pełny model **fisheye** wymaga szerokiego kąta i wielu widoków przy krawędziach – stąd znaczenie klatek z `output_sequence.mp4`, nawet przy wyższym RMS.

## 9. Skrypty (podsumowanie)

| Plik | Rola |
|---|---|
| `select_frames.py` | wybór klatek z MP4 |
| `label_corners.py` | półautomatyczne CSV |
| `auto_corners.py` | SB na gęstych klatkach |
| `calibrate_fisheye.py` | kalibracja + LUT + SciPy |
| `make_panorama.py` | panorama i undistort |
| `compare_calibrations.py` | zestawy porównawcze |
| `fisheye_common.py` | geometria, LUT, jakość siatki |
| `annotate_event.py` | korekta ręczna (GUI) |

## 10. Odtworzenie wyników

```bash
cd lab04
source .venv/bin/activate
python select_frames.py
python label_corners.py
python calibrate_fisheye.py --csv-dir csv --out results/lab_video
python make_panorama.py --make-video
python compare_calibrations.py
./toPDF.sh
```

## 11. Wnioski

1. Na EVK4 + Fujinon 185° sensowną kalibrację fisheye da się uzyskać wyłącznie z wielu widoków szachownicy **w różnych rejonach kadru** – co potwierdza selekcja 18 klatek z zajęć (centrum, boki, skośne ujęcia).
2. Półautomatyczne dopasowanie linii zdarzeń skaluje się lepiej niż sam `findChessboardCornersSB`, ale do RMS ≤ 0.5 px zwykle potrzebna jest ręczna korekta (`annotate_event.py`) lub kilka iteracji na najlepszych klatkach.
3. Wygenerowana panorama cylindryczna rozciąga poziome pole widzenia bez ucinania górnej/dolnej części typowej dla fish-eye crop – zgodnie z instrukcją laboratorium.

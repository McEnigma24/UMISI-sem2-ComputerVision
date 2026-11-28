"""
================================================================================
INFORMACJA O STRUKTURZE DANYCH, ETYKIETACH ORAZ LOGICE DZIAŁANIA MODUŁU
================================================================================
1. STRUKTURA KATALOGÓW WEJŚCIOWYCH:
   - Katalog masek (masks_root):
     Zawiera podfoldery odpowiadające poszczególnym nagraniom wykonawców, np.:
       001_d26arrd1/
           00001_mask.png
           00002_mask.png
           ...
       044_b5faghdg/
           ...
       044_b5f6wze1_/   <-- Znak '_' na końcu oznacza powtórzone nagranie tej samej osoby (ID: 044).

   - Format obrazów masek:
     Obrazy binarne PNG w skali szarości, zawierające wyłącznie dwie wartości pikseli:
       * 0   (tło)
       * 255 (obiekt / sylwetka)
     Wewnątrz DataLoadera wartości te są konwertowane do tensora zmiennoprzecinkowego
     o wartościach {0.0, 1.0}.

2. STRUKTURA PLIKÓW ETYKIET (labels_root):
   - Dla każdego podfolderu z maskami istnieje odpowiadający mu plik CSV o identycznej nazwie:
       np. '001_d26arrd1.csv' oraz '044_b5f6wze1_.csv'.
   - Format wierszy w pliku CSV (bez nagłówka):
       kolumna 0: numer klatki (np. '0001' odpowiada plikowi '00001_mask.png')
       kolumna 1: wartość pomocnicza (pomijana podczas parsowania)
       kolumna 2: etykieta klasy:
           * '-001' (lub wartość <= 0) -> klatka niepoprawna / tło -> mapowana na klasę 0
           * '0001' .. '0016'          -> 16 poprawnych klas akcji -> mapowane na klasy 1 .. 16
     Łącznie sieć neuronowa operuje na 17 klasach (indeksy od 0 do 16).

3. PODEJŚCIE PRZESUWNEGO OKNA (SLIDING WINDOW):
   - Sekwencja klatek dzielona jest na okna o stałej długości `window_size` (domyślnie 11).
   - Krok przesunięcia (stride) obliczany jest na podstawie parametru `overlap` (domyślnie 0.5 = 50%):
       krok = max(1, int(window_size * (1.0 - overlap)))
     Dla window_size=11 i overlap=0.5 krok wynosi 5 (okna startują od klatek: 0, 5, 10, 15...).
   - Etykieta całego okna wyznaczana jest na dwa sposoby (`label_mode`):
       * 'vote'   -> głosowanie większościowe (dominanta z klatek w oknie)
       * 'median' -> zaokrąglona mediana etykiet z klatek w oknie

4. PODZIAŁ NIEZALEŻNY OD OSOBY (PERSON-INDEPENDENT SPLIT):
   - Identyfikator osoby (np. '044') wyciągany jest z prefiksu nazwy podfolderu.
   - Wszystkie nagrania danej osoby — w tym nagrania powtórzone z sufiksem '_' —
     trafiają wyłącznie do jednego zbioru (treningowego ALBO testowego), co całkowicie
     eliminuje wyciek danych (data leakage) pomiędzy zbiorami.

5. GWARANCJA STAŁEGO ROZMIARU (H, W) W CAŁYM ZBIORZE:
   - Jeśli `target_size` nie zostanie podany jawnie (`None`), klasa automatycznie odczytuje
     wymiar pierwszej maski w zbiorze i wymusza go dla wszystkich obrazów (metodą NEAREST),
     co zapobiega błędowi `RuntimeError: Trying to resize storage that is not resizable`.
================================================================================
"""

from collections import Counter
import csv
import glob
import os
from typing import Literal

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset


class BinaryMaskWindowDataset(Dataset):
    """
    Wydajny zbiór danych PyTorch (Dataset) do klasyfikacji sekwencji masek binarnych
    z wykorzystaniem przesuwnego okna czasowego (sliding window).
    """

    def __init__(
        self,
        masks_root: str,
        labels_root: str,
        window_size: int = 11,
        overlap: float = 0.5,
        label_mode: Literal["vote", "median"] = "vote",
        person_ids: list[str] | None = None,
        channel_first_3d: bool = True,
        drop_all_zero_windows: bool = False,
        cache_in_ram: bool = False,
        target_size: tuple[int, int] | None = None,
    ) -> None:
        """
        Inicjalizuje zbiór danych oraz buduje indeks okien czasowych.

        Parametry:
            masks_root: Ścieżka do głównego katalogu zawierającego podfoldery z maskami.
            labels_root: Ścieżka do katalogu ('label') z plikami CSV.
            window_size: Liczba kolejnych klatek w jednym oknie (domyślnie 11).
            overlap: Współczynnik nakładania się okien z przedziału [0.0, 1.0).
                     Dla window_size=11 i overlap=0.5 krok przesunięcia wynosi 5 klatek.
            label_mode: Metoda wyznaczania etykiety okna: 'vote' (głosowanie) lub 'median' (mediana).
            person_ids: Opcjonalna lista identyfikatorów osób (np. ['001', '044']), które mają
                        zostać włączone do tego zbioru danych.
            channel_first_3d: Jeśli True, zwraca tensor o kształcie (C=1, T, H, W) — idealny dla
                              sieci konwolucyjnych 3D (np. ResNet3D, R(2+1)D).
                              Jeśli False, zwraca (T, C=1, H, W) — idealny dla sieci 2D CNN + LSTM/Transformer.
            drop_all_zero_windows: Jeśli True, odrzuca okna, w których wszystkie klatki mają klasę 0.
            cache_in_ram: Jeśli True, przechowuje wczytane maski w pamięci RAM jako tablice uint8,
                          co wielokrotnie przyspiesza kolejne epoki treningu.
            target_size: Opcjonalny docelowy rozmiar masek (wysokość, szerokość), np. (256, 256).
                         Jeśli None, rozmiar jest automatycznie wykrywany z pierwszej maski
                         i wymuszany dla wszystkich pozostałych obrazów w zbiorze.
        """
        super().__init__()
        if window_size < 1:
            raise ValueError("Parametr 'window_size' musi być >= 1.")
        if not (0.0 <= overlap < 1.0):
            raise ValueError("Parametr 'overlap' musi należeć do przedziału [0.0, 1.0).")
        if label_mode not in ("vote", "median"):
            raise ValueError("Parametr 'label_mode' musi mieć wartość 'vote' lub 'median'.")

        self.masks_root = masks_root
        self.labels_root = labels_root
        self.window_size = window_size
        self.step = max(1, int(window_size * (1.0 - overlap)))
        self.label_mode = label_mode
        self.channel_first_3d = channel_first_3d
        self.drop_all_zero_windows = drop_all_zero_windows
        self.cache_in_ram = cache_in_ram
        self.target_size = target_size

        # Podręczna pamięć RAM mapująca ścieżkę pliku na tablicę numpy uint8 {0, 1}
        self._ram_cache: dict[str, np.ndarray] = {}

        # Lista wszystkich próbek (okien):
        # (krotka_ścieżek_klatek, etykieta_okna, nazwa_podfolderu, id_osoby, indeks_startowy)
        self.samples: list[tuple[tuple[str, ...], int, str, str, int]] = []

        self._build_index(person_ids)

        # Automatyczne wykrycie globalnego rozmiaru (H, W) z pierwszej maski w zbiorze,
        # jeśli `target_size` nie został podany jawnie. Zapobiega to różnym rozmiarom
        # tensorów z różnych podfolderów w jednej paczce (batch).
        if self.target_size is None and self.samples:
            first_sample, *_ = self.samples
            first_paths, *_ = first_sample
            first_mask_path, *_ = first_paths
            with Image.open(first_mask_path) as sample_img:
                w, h = sample_img.size
                self.target_size = (h, w)

    @staticmethod
    def extract_person_id(folder_name: str) -> str:
        """
        Wyodrębnia znormalizowany identyfikator osoby (prefiks przed pierwszym znakiem '_'):
            '044_b5faghdg'  -> '044'
            '044_b5f6wze1_' -> '044'
        """
        person_id, *_ = folder_name.split("_")
        return person_id

    @staticmethod
    def _parse_csv_labels(csv_path: str) -> dict[int, int]:
        """
        Parsuje pojedynczy plik etykiet <podfolder>.csv:
            - kolumna 0: numer klatki (np. '0001' -> 1)
            - kolumna 2: etykieta klasy ('-001' -> 0, '0001'..'0016' -> 1..16)
        """
        frame_to_label: dict[int, int] = {}
        with open(csv_path, mode="r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            for row in reader:
                if not row or len(row) < 3:
                    continue

                # Bezpieczne rozpakowanie kolumn bez indeksowania nawiasowego
                frame_str, _, label_str, *_ = row
                frame_str = frame_str.strip()
                label_str = label_str.strip()

                # Pominięcie ewentualnego wiersza nagłówka
                if not frame_str.lstrip("-").isdigit():
                    continue

                frame_idx = int(frame_str)
                raw_label = int(label_str)

                # Klasa -001 (lub <= 0) oznacza klatkę niepoprawną -> mapujemy na klasę 0
                clean_label = 0 if raw_label <= 0 else raw_label
                frame_to_label[frame_idx] = clean_label

        return frame_to_label

    @staticmethod
    def _extract_frame_num(mask_filename: str) -> int:
        """
        Wyodrębnia numer klatki z nazwy pliku maski, np.:
            '00001_mask.png' -> 1
            '00011_mask.png' -> 11
        """
        base = os.path.basename(mask_filename)
        num_part, *_ = base.split("_")
        return int(num_part)

    def _aggregate_labels(self, window_labels: list[int]) -> int:
        """
        Wyznacza pojedynczą etykietę dla całego okna klatek:
            - 'vote': najczęściej występująca klasa w oknie (dominanta),
            - 'median': mediana zaokrąglona do najbliższej liczby całkowitej.
        """
        if self.label_mode == "vote":
            counts = Counter(window_labels)
            top_label, _ = counts.most_common(1).pop()
            return top_label
        return int(np.round(np.median(window_labels)))

    def _build_index(self, person_ids: list[str] | None) -> None:
        """
        Skanuje podfoldery z maskami, dopasowuje pliki CSV i generuje przesuwne okna.
        """
        if not os.path.isdir(self.masks_root):
            raise FileNotFoundError(f"Nie znaleziono katalogu z maskami: '{self.masks_root}'")

        if not os.path.isdir(self.labels_root):
            raise FileNotFoundError(f"Nie znaleziono katalogu z etykietami: '{self.labels_root}'")

        subfolder_paths = sorted(
            [p for p in glob.glob(os.path.join(self.masks_root, "*")) if os.path.isdir(p)]
        )

        # Normalizacja identyfikatorów osób (np. '44' -> '044')
        allowed_persons = (
            {p.zfill(3) if p.isdigit() else p for p in person_ids}
            if person_ids is not None
            else None
        )

        for folder_path in subfolder_paths:
            folder_name = os.path.basename(folder_path)
            person_id = self.extract_person_id(folder_name)

            # Filtrowanie po osobach (gwarancja braku przecieku między treningiem a testem)
            if allowed_persons is not None and person_id not in allowed_persons:
                continue

            csv_path = os.path.join(self.labels_root, f"{folder_name}.csv")
            if not os.path.isfile(csv_path):
                print(f"[Ostrzeżenie] Brak pliku CSV dla podfolderu '{folder_name}': {csv_path}")
                continue

            frame_to_label = self._parse_csv_labels(csv_path)
            png_paths = sorted(glob.glob(os.path.join(folder_path, "*_mask.png")))

            aligned_paths: list[str] = []
            aligned_labels: list[int] = []

            # Dopasowanie każdej maski do odpowiadającego jej wiersza w pliku CSV po numerze klatki
            for p in png_paths:
                f_num = self._extract_frame_num(p)
                if f_num in frame_to_label:
                    aligned_paths.append(p)
                    aligned_labels.append(frame_to_label[f_num])

            num_frames = len(aligned_paths)
            if num_frames < self.window_size:
                continue

            # Generowanie okien z zadanym krokiem (np. 0, 5, 10, ...)
            for start_idx in range(0, num_frames - self.window_size + 1, self.step):
                end_idx = start_idx + self.window_size
                w_labels = aligned_labels[start_idx:end_idx]

                if self.drop_all_zero_windows and all(lbl == 0 for lbl in w_labels):
                    continue

                agg_label = self._aggregate_labels(w_labels)
                w_paths = tuple(aligned_paths[start_idx:end_idx])
                self.samples.append((w_paths, agg_label, folder_name, person_id, start_idx))

    def _load_mask(self, path: str) -> np.ndarray:
        """
        Wczytuje pojedynczą maskę binarną PNG z dysku (lub z pamięci RAM, jeśli włączono
        cache_in_ram=True), wymusza jej docelowy rozmiar self.target_size (H, W)
        oraz konwertuje wartości pikseli z zakresu {0, 255} na tablicę binarną uint8 {0, 1}.
        """
        if self.cache_in_ram and path in self._ram_cache:
            return self._ram_cache[path]

        with Image.open(path) as img:
            img_gray = img.convert("L")

            if self.target_size is not None:
                target_h, target_w = self.target_size
                # Biblioteka PIL przyjmuje wymiary w kolejności (szerokość, wysokość)
                if img_gray.size != (target_w, target_h):
                    img_gray = img_gray.resize(
                        (target_w, target_h), resample=Image.Resampling.NEAREST
                    )

            arr = np.ascontiguousarray(np.asarray(img_gray, dtype=np.uint8) > 127, dtype=np.uint8)

        if self.cache_in_ram:
            self._ram_cache[path] = arr

        return arr

    def get_included_subfolders(self) -> list[str]:
        """Zwraca posortowaną listę unikalnych podfolderów użytych w tym zbiorze."""
        return sorted({folder_name for _, _, folder_name, _, _ in self.samples})

    def get_included_persons(self) -> list[str]:
        """Zwraca posortowaną listę unikalnych identyfikatorów osób użytych w tym zbiorze."""
        return sorted({person_id for _, _, _, person_id, _ in self.samples})

    def get_class_distribution(self) -> dict[int, int]:
        """Zwraca posortowany słownik {id_klasy: liczba_okien}."""
        counts = Counter(agg_label for _, agg_label, _, _, _ in self.samples)
        return dict(sorted(counts.items()))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Pobiera pojedynczą próbkę treningową/testową odpowiadającą jednemu oknu czasowemu
        o długości self.window_size (np. 11 kolejnych klatek).
        """
        w_paths, label, _, _, _ = self.samples[idx]

        # Połączenie klatek (H, W) w trójwymiarową tablicę czasoprzestrzenną (T, H, W)
        frames = np.stack([self._load_mask(p) for p in w_paths], axis=0)

        # Użycie torch.tensor(...) tworzy świeży, natywny bufor pamięci PyTorch (Storage),
        # eliminując błąd Trying to resize storage that is not resizable w Windows.
        tensor = torch.tensor(frames, dtype=torch.float32)

        if self.channel_first_3d:
            # Dodanie wymiaru kanału na początku -> kształt: (C=1, T, H, W)
            tensor = tensor.unsqueeze(0)
        else:
            # Dodanie wymiaru kanału po wymiarze czasu -> kształt: (T, C=1, H, W)
            tensor = tensor.unsqueeze(1)

        return tensor, torch.tensor(label, dtype=torch.long)


def get_person_splits(
    masks_root: str,
    test_ratio: float = 0.2,
    seed: int = 42,
    force_train_persons: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    """
    Tworzy rozłączny podział osób na zbiór treningowy i testowy (Person-Independent Split).
    Wszystkie podfoldery należące do tej samej osoby (w tym powtórzone nagrania z '_')
    zostają przypisane wyłącznie do jednego ze zbiorów.
    """
    if not os.path.isdir(masks_root):
        raise FileNotFoundError(f"Nie znaleziono katalogu z maskami: '{masks_root}'")

    subfolders = [
        os.path.basename(p)
        for p in glob.glob(os.path.join(masks_root, "*"))
        if os.path.isdir(p)
    ]
    all_persons = sorted({BinaryMaskWindowDataset.extract_person_id(name) for name in subfolders})

    forced = {p.zfill(3) if p.isdigit() else p for p in (force_train_persons or [])}
    remaining = [p for p in all_persons if p not in forced]

    rng = np.random.default_rng(seed)
    shuffled_remaining = rng.permutation(remaining).tolist()

    num_test = max(1, int(round(len(all_persons) * test_ratio))) if len(remaining) > 1 else 0
    test_persons = sorted(shuffled_remaining[:num_test])
    train_persons = sorted(list(forced) + shuffled_remaining[num_test:])

    return train_persons, test_persons


def create_dataloaders(
    masks_root: str,
    labels_root: str,
    window_size: int = 11,
    overlap: float = 0.5,
    label_mode: Literal["vote", "median"] = "vote",
    batch_size: int = 32,
    test_ratio: float = 0.2,
    seed: int = 42,
    force_train_persons: list[str] | None = None,
    channel_first_3d: bool = True,
    drop_all_zero_windows: bool = False,
    cache_in_ram: bool = False,
    num_workers: int = 4,
    target_size: tuple[int, int] | None = None,
) -> tuple[DataLoader, DataLoader, BinaryMaskWindowDataset, BinaryMaskWindowDataset]:
    """
    Funkcja pomocnicza tworząca gotowe obiekty DataLoader (treningowy i testowy)
    z gwarancją rozłączności osób oraz spójnego rozmiaru masek między zbiorami.
    """
    train_persons, test_persons = get_person_splits(
        masks_root=masks_root,
        test_ratio=test_ratio,
        seed=seed,
        force_train_persons=force_train_persons,
    )

    train_dataset = BinaryMaskWindowDataset(
        masks_root=masks_root,
        labels_root=labels_root,
        window_size=window_size,
        overlap=overlap,
        label_mode=label_mode,
        person_ids=train_persons,
        channel_first_3d=channel_first_3d,
        drop_all_zero_windows=drop_all_zero_windows,
        cache_in_ram=cache_in_ram,
        target_size=target_size,
    )

    # Przekazanie wykrytego rozmiaru ze zbioru treningowego do testowego zapewnia 100% zgodności
    effective_target_size = target_size or train_dataset.target_size

    test_dataset = BinaryMaskWindowDataset(
        masks_root=masks_root,
        labels_root=labels_root,
        window_size=window_size,
        overlap=overlap,
        label_mode=label_mode,
        person_ids=test_persons,
        channel_first_3d=channel_first_3d,
        drop_all_zero_windows=drop_all_zero_windows,
        cache_in_ram=cache_in_ram,
        target_size=effective_target_size,
    )

    use_persistent = num_workers > 0
    use_pin = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin,
        persistent_workers=use_persistent,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin,
        persistent_workers=use_persistent,
    )

    return train_loader, test_loader, train_dataset, test_dataset

import cv2
import numpy as np
import os
import argparse

# ==============================================================================
# STAŁE KONFIGURACYJNE (SPÓJNE Z MOCOWANIEM MATRYCY EVK4 HD I OBIEKTYWU FUJINON)
# ==============================================================================
CHESSBOARD_INTERNAL_CORNERS_X = 8  # Liczba wewnętrznych rogów w poziomie
CHESSBOARD_INTERNAL_CORNERS_Y = 6  # Liczba wewnętrznych rogów w pionie
TOTAL_CORNERS = CHESSBOARD_INTERNAL_CORNERS_X * CHESSBOARD_INTERNAL_CORNERS_Y

# Foldery wejściowe i wyjściowe
IMGS_FOLDER = 'imgs'
CSV_FOLDER = 'csv'
# ==============================================================================

# Zmienne globalne kontrolujące stan aplikacji
clicked_points = []
img_display = None
img_original = None
window_name = "Prophesee EVK4 Annotator [Fujinon 1.8mm]"

def redraw_image():
    """Przerysowuje obraz, nakładając aktualną listę punktów oraz linie pomocnicze."""
    global img_display, clicked_points, img_original
    img_display = img_original.copy()
    
    # Rysowanie punktów
    for idx, pt in enumerate(clicked_points):
        # Rysowanie czerwonego kropki/krzyżyka
        cv2.circle(img_display, pt, 4, (0, 0, 255), -1)
        cv2.putText(img_display, str(idx + 1), (pt[0] + 5, pt[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
        
    # Informacja o statusie na ekranie
    status_text = f"Punkty: {len(clicked_points)} / {TOTAL_CORNERS}"
    color = (0, 255, 0) if len(clicked_points) == TOTAL_CORNERS else (0, 165, 255)
    cv2.putText(img_display, status_text, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    
    cv2.imshow(window_name, img_display)

def mouse_callback(event, x, y, flags, param):
    """Obsługa zdarzeń myszy: kliknięcie dodaje punkt, dwuklik usuwa ostatni."""
    global clicked_points
    
    if event == cv2.EVENT_LBUTTONDOWN:
        # Rejestrujemy tylko pojedyncze kliknięcie, jeśli limit nie został przekroczony
        if len(clicked_points) < TOTAL_CORNERS:
            clicked_points.append((x, y))
            redraw_image()
            
    elif event == cv2.EVENT_LBUTTONDBLCLK:
        # Dwuklik usuwa ostatnio dodany punkt (cofnij)
        if len(clicked_points) > 0:
            # Ponieważ EVENT_LBUTTONDOWN odpala się tuż przed dwuklikiem, 
            # musimy usunąć punkt dodany przez pierwsze kliknięcie ORAZ punkt poprzedni.
            clicked_points.pop() # Usuwa punkt z błędnego pierwszego kliknięcia dwukliku
            if len(clicked_points) > 0:
                clicked_points.pop() # Usuwa faktyczny poprzedni punkt
            redraw_image()

def main():
    global img_original, clicked_points
    
    # Parser argumentów CLI
    parser = argparse.ArgumentParser(description="Narzędzie do adnotacji i korekcji rogów szachownicy.")
    parser.add_argument('--img', type=str, required=True, help="Nazwa pliku graficznego, np. image_00400.jpg")
    args = parser.parse_args()
    
    # Wyznaczanie ścieżek do plików
    base_name = os.path.splitext(args.img)[0]
    img_path = os.path.join(IMGS_FOLDER, f"{base_name}.jpg")
    csv_path = os.path.join(CSV_FOLDER, f"{base_name}.csv")
    
    # Sprawdzenie dostępności obrazu
    if not os.path.exists(img_path):
        print(f"[BŁĄD] Nie znaleziono pliku graficznego: {img_path}")
        return

    img_original = cv2.imread(img_path)
    
    # Automatyczne wykrywanie istniejących adnotacji (Opcja korekcji/Reload)
    if os.path.exists(csv_path):
        print(f"[RELOAD] Znaleziono istniejący plik adnotacji: {csv_path}. Wczytuję punkty do korekty...")
        try:
            pts_loaded = np.loadtxt(csv_path, delimiter=',')
            if len(pts_loaded.shape) == 2 and pts_loaded.shape[1] == 2:
                clicked_points = [tuple(map(int, p)) for p in pts_loaded]
                print(f"Pomyślnie załadowano {len(clicked_points)} punktów.")
            else:
                print("[Ostrzeżenie] Plik CSV ma nieprawidłowy format. Zaczynam od zera.")
        except Exception as e:
            print(f"[Ostrzeżenie] Błąd podczas wczytywania CSV: {e}. Zaczynam od zera.")
    else:
        print(f"[NOWY] Brak pliku CSV. Tworzenie nowej sekwencji adnotacji dla {args.img}.")

    # Inicjalizacja okna OpenCV
    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_callback)
    
    redraw_image()
    
    print("\nInstrukcja obsługi:")
    print(" -> Lewe kliknięcie myszy: Dodaj punkt")
    print(" -> Podwójne kliknięcie: Usuń ostatni punkt (Cofnij)")
    print(" -> Klawisz [S]: Zapisz punkty do CSV i wyjdź")
    print(" -> Klawisz [R]: Resetuj wszystkie punkty na tym obrazie")
    print(" -> Klawisz [ESC]: Wyjdź bez zapisywania")
    
    while True:
        key = cv2.waitKey(1) & 0xFF
        
        # Zapisz i zamknij (Klawisz 'S')
        if key == ord('s') or key == ord('S'):
            if len(clicked_points) != TOTAL_CORNERS:
                print(f"[OSTRZEŻENIE] Zaznaczono {len(clicked_points)} z {TOTAL_CORNERS} punktów. Czy na pewno zapisać? (t/n)")
                confirm = input().strip().lower()
                if confirm != 't':
                    continue
            
            # Tworzenie struktury folderów, jeśli nie istnieje
            os.makedirs(CSV_FOLDER, exist_ok=True)
            
            # Zapis tablicy do formatu CSV
            np.savetxt(csv_path, np.array(clicked_points, dtype=np.int32), fmt='%d', delimiter=',')
            print(f"[ZAPISANO] Punkty zostały pomyślnie wyeksportowane do: {csv_path}")
            break
            
        # Resetowanie punktów (Klawisz 'R')
        elif key == ord('r') or key == ord('R'):
            clicked_points = []
            print("[RESET] Wyczyszczono listę punktów dla bieżącej klatki.")
            redraw_image()
            
        # Wyjście awaryjne bez zapisu (Klawisz ESC)
        elif key == 27:
            print("[ANULOWANO] Zamknięto program bez zapisywania zmian.")
            break

    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()

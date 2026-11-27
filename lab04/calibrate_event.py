import cv2
import numpy as np
import glob
import os

# ==============================================================================
# STAŁE KONFIGURACYJNE
# ==============================================================================
CHESSBOARD_INTERNAL_CORNERS_X = 8  # 9 pól w rzędzie daje 8 wewnętrznych rogów
CHESSBOARD_INTERNAL_CORNERS_Y = 6  # 7 pól w kolumnie daje 6 wewnętrznych rogów
SQUARE_SIZE_METERS = 0.04          # Rozmiar boku kwadratu: 4 cm = 0.04 m

IMAGE_WIDTH = 1280
IMAGE_HEIGHT = 720
SENSOR_PIXEL_SIZE_MM = 0.00486     # Rozmiar piksela Sony IMX636 (4.86 um)
LENS_FOCAL_LENGTH_MM = 1.8         # Ogniskowa obiektywu Fujinon FE185C057HA-1

# Podfolder zawierający pliki sekwencji .csv
CSV_SUBFOLDER = 'csv'

PANORAMA_WIDTH = 1280
PANORAMA_HEIGHT = 720
PANORAMA_FOV_H_DEG = 185.0
PANORAMA_FOV_V_DEG = 105.0
# ==============================================================================

# 1. Definicja punktów idealnych 3D (Z=0, jednostki: metry)
pattern_size = (CHESSBOARD_INTERNAL_CORNERS_X, CHESSBOARD_INTERNAL_CORNERS_Y)
total_corners = CHESSBOARD_INTERNAL_CORNERS_X * CHESSBOARD_INTERNAL_CORNERS_Y

objp = np.zeros((1, total_corners, 3), np.float32)
objp[0, :, :2] = np.mgrid[0:CHESSBOARD_INTERNAL_CORNERS_X, 0:CHESSBOARD_INTERNAL_CORNERS_Y].T.reshape(-1, 2) * SQUARE_SIZE_METERS

objpoints = []  # Trójwymiarowe punkty rzeczywiste
imgpoints = []  # Dwuwymiarowe punkty z plików CSV

# Wyszukiwanie wszystkich plików CSV w podfolderze csv/
csv_pattern = os.path.join(CSV_SUBFOLDER, '*.csv')
csv_files = sorted(glob.glob(csv_pattern))

if not csv_files:
    raise FileNotFoundError(f"Nie znaleziono plików .csv w podfolderze: {CSV_SUBFOLDER}/")

print(f"Znaleziono {len(csv_files)} plików sekwencji CSV do wczytania.")

# 2. Parsowanie plików CSV
for csv_path in csv_files:
    try:
        # Wczytanie współrzędnych X, Y (obsługuje separatory przecinkowe)
        corners_list = np.loadtxt(csv_path, delimiter=',')
        
        # Walidacja kształtu danych wejściowych
        if corners_list.shape != (total_corners, 2):
            print(f"[BŁĄD] Plik {csv_path} ma niepoprawny kształt danych {corners_list.shape}. Oczekiwano ({total_corners}, 2). Pomijam.")
            continue
            
        # Konwersja do struktury wymaganej przez cv2.fisheye (Float32, kształt: (N, 1, 2))
        corners_np = corners_list.astype(np.float32).reshape(-1, 1, 2)
        
        imgpoints.append(corners_np)
        objpoints.append(objp)
        print(f"[Wczytano] Pomyślnie zaimportowano punkty z: {csv_path}")
        
    except Exception as e:
        print(f"[BŁĄD] Nie udało się sparsować pliku {csv_path}. Powód: {e}")

if len(objpoints) < 3:
    raise RuntimeError("Za mało poprawnych plików CSV (wymagane minimum 3 stabilne klatki do kalibracji).")

# 3. Matematyczna kalibracja modelu F-Theta (KB4 / FK4)
f_nominal_px = LENS_FOCAL_LENGTH_MM / SENSOR_PIXEL_SIZE_MM
K_initial = np.array([
    [f_nominal_px, 0.0,          IMAGE_WIDTH / 2.0],
    [0.0,          f_nominal_px, IMAGE_HEIGHT / 2.0],
    [0.0,          0.0,          1.0]
], dtype=np.float32)

D_initial = np.zeros((4, 1), dtype=np.float32)

# Flagi konfiguracji optymalizacyjnej dla sensorów Prophesee i optyki Fujinon
calibration_flags = cv2.fisheye.CALIB_USE_INTRINSIC_GUESS + cv2.fisheye.CALIB_FIX_SKEW + cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC

print(f"\nUruchamianie silnika kalibracji OpenCV Fisheye dla {len(objpoints)} klatek...")
rms, K_calibrated, D_calibrated, _, _ = cv2.fisheye.calibrate(
    objpoints, imgpoints, (IMAGE_WIDTH, IMAGE_HEIGHT),
    K_initial, D_initial, flags=calibration_flags,
    criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 300, 1e-7)
)

print(f"\n================ MATRYCA I WSPÓŁCZYNNIKI SPECYFIKACJI ================")
print(f"Błąd reprojekcji (RMS dla ręcznych punktów): {rms:.4f} piksela")
print(f"Wyznaczona macierz wewnętrzna K:\n{K_calibrated}")
print(f"Współczynniki dystorsji D (k1, k2, k3, k4): {D_calibrated.flatten()}")
print(f"======================================================================\n")


# 4. Generowanie transformacji Panoramy Cylindrycznej
def build_panoramic_lut(K, D):
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    k1, k2, k3, k4 = D.flatten()
    
    fov_h_rad = np.radians(PANORAMA_FOV_H_DEG)
    fov_v_rad = np.radians(PANORAMA_FOV_V_DEG)
    
    i, j = np.meshgrid(np.arange(PANORAMA_WIDTH), np.arange(PANORAMA_HEIGHT))
    
    phi = (i / PANORAMA_WIDTH - 0.5) * fov_h_rad
    y_cyl = (0.5 - j / PANORAMA_HEIGHT) * fov_v_rad
    
    # Rzutowanie punktu cylindra na sferyczny wektor kierunkowy 3D
    X = np.sin(phi)
    Y = y_cyl
    Z = np.cos(phi)
    
    rho = np.sqrt(X**2 + Y**2)
    rho = np.where(rho == 0, 1e-8, rho)
    
    theta = np.arctan2(rho, Z)
    
    # Wielomian dystorsji radialnej F-Theta czwartego stopnia
    theta_d = theta * (1.0 + k1*(theta**2) + k2*(theta**4) + k3*(theta**6) + k4*(theta**8))
    
    # Mapowanie na piksele wejściowe matrycy 1280x720 kamery Prophesee
    map_x = fx * (theta_d / rho) * X + cx
    map_y = fy * (theta_d / rho) * Y + cy
    
    return map_x.astype(np.float32), map_y.astype(np.float32)

print("Generowanie tablic mapowania LUT dla Panoramy...")
map_pan_x, map_pan_y = build_panoramic_lut(K_calibrated, D_calibrated)

# Zapisanie macierzy kalibracji oraz map LUT, aby móc ich użyć w potoku przetwarzania zdarzeń
np.save('K_calibrated.npy', K_calibrated)
np.save('D_calibrated.npy', D_calibrated)
np.save('map_pan_x.npy', map_pan_x)
np.save('map_pan_y.npy', map_pan_y)
print("Pomyślnie zapisano pliki konfiguracyjne (.npy) do ponownego użycia.")

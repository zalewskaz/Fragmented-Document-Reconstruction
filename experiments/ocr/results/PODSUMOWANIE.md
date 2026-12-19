# Eksperyment OCR – podsumowanie

Skrypt: `experiments/ocr/ocr_experiment.py`. Dane: pliki CSV w tym folderze. Strony z FUNSD, każdy krok osobno (pomiary czasu niezaburzone).

## 1. Odczyt całych stron (50 stron testowych FUNSD) – `reading.csv`

| silnik | CER | F1 słów | s/stronę |
|---|---|---|---|
| RapidOCR v6 small, ustawienia benchmarku | 0,088 | 0,780 | 1,32 |
| docTR (FAST + CRNN) | 0,088 | 0,752 | 3,10 |
| RapidOCR v6 medium | 0,115 | 0,772 | 4,27 |
| RapidOCR v6 small, domyślne | 0,124 | 0,761 | 0,95 |
| RapidOCR v4 mobile en | 0,174 | 0,660 | 0,96 |
| RapidOCR v5 server | 0,219 | 0,628 | 5,21 |
| EasyOCR | 0,234 | 0,448 | 3,46 |
| Tesseract 5 (LSTM) | 0,291 | 0,540 | 0,36 |

## 2. Odczyt kawałków pociętych metodami modułu 1 (20 stron, 1521 kawałków) – `fragments.csv`

| silnik | F1 słów | CER (całe słowa) | s/kawałek |
|---|---|---|---|
| RapidOCR v6 medium | 0,745 | 0,207 | 1,35 |
| RapidOCR v6 small, nowe ustawienia benchmarku | 0,726 | 0,228 | 0,88 |
| RapidOCR v6 small, domyślne | 0,725 | 0,231 | 0,26 |
| docTR | 0,640 | 0,277 | 1,03 |
| RapidOCR v5 server | 0,627 | 0,271 | 2,54 |
| RapidOCR v4 mobile en | 0,554 | 0,258 | 0,22 |
| Tesseract 5 | 0,452 | 0,488 | 0,08 |
| EasyOCR | 0,392 | 0,407 | 0,28 |

Na kawałkach RapidOCR v6 nadal wygrywa; docTR, remisujący na całych stronach, wyraźnie traci.
Najtrudniejsze cięcia: łamane wielokąty (CER 0,34) i paski pionowe (0,29); najłatwiejsze proste wielokąty i prostokąty (~0,17–0,18).

## 3. Która metryka (20 stron `val`, uszkodzenia: zamiany i obroty kawałków) – `metric.csv`

CER w kolejności czytania najlepiej rośnie z uszkodzeniem (Spearman: zamiany 0,83, obroty 0,77–0,78);
CER w kolejności silnika 0,77/0,71; 1 − F1 słów tylko ~0,5 dla zamian (worek słów nie widzi kolejności).
Stare i nowe ustawienia benchmarku dają praktycznie tę samą jakość metryki.

## 4. Orientacja i MIN_LINES (320 kafelków) – `orientation.csv`

| metoda | rozstrzyga | trafne wśród rozstrzygniętych | błędne wśród wszystkich |
|---|---|---|---|
| RapidOCR, MIN_LINES 1 | 0,753 | 0,846 | 0,116 |
| RapidOCR, MIN_LINES 2 | 0,622 | 0,899 | 0,062 |
| **RapidOCR, MIN_LINES 3** | 0,531 | 0,918 | 0,044 |
| RapidOCR, MIN_LINES 4 | 0,416 | 0,917 | 0,034 |
| RapidOCR, MIN_LINES 6 | 0,278 | 0,910 | 0,025 |
| Tesseract OSD | 0,109 | 0,657 | 0,037 |
| EasyOCR (najlepszy z 4 obrotów) | 0,794 | 0,807 | 0,153 |
| docTR | 1,000 | 0,553 | 0,447 |

Powyżej 3 linii trafność już nie rośnie, a spada liczba rozstrzygniętych – MIN_LINES = 3 uzasadnione.

## 5. Siatka parametrów RapidOCR – `grid_tuning.csv`, `grid_test.csv`

Wartości z literatury: DB (Liao i in., AAAI 2020, arXiv 1911.08947: próg 0,2, unclip 1,5, rozmiary 736–1152),
PaddleOCR (det_db_thresh 0,3, box_thresh 0,6, unclip 1,5, limit 960), domyślne RapidOCR 3.10 (0,3 / 0,5 / 1,6 / 736).
Strojenie na 30 stronach treningowych, test na 50 stronach testowych.

Najlepsze: thresh 0,3, box_thresh 0,3, unclip 1,5, limit_side_len 1600, text_score 0,5, bez klasyfikatora kierunku.
Test: CER 0,085 vs 0,088 (stare ustawienia benchmarku) vs 0,124 (domyślne). Lepsze na 32 stronach, gorsze na 10;
Wilcoxon p = 0,002; 95% CI różnicy 0,0014–0,0064. Najważniejsze: limit_side_len 1600 i unclip 1,5; box_thresh prawie bez znaczenia.

Źródła: Liao i in. 2020 (arXiv 1911.08947); PaddleOCR inference args
(paddleocr.ai/v3.6.0/en/version2.x/ppocr/blog/inference_args.html); dokumentacja RapidOCR
(rapidai.github.io/RapidOCRDocs/main/install_usage/rapidocr/parameters); FUNSD (arXiv 1905.13538); PP-OCR (arXiv 2009.09941).

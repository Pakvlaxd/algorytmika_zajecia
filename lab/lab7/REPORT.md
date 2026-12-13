# Sprawozdanie – Laboratorium 7
**Temat:** Gotowe architektury CNN – przegląd i porównanie  
**Autor:** Michał Pakuła
**Grupa:** GL0.3
**Data:** 01.12.2026

## 1. Cel ćwiczenia
Celem było porównanie sześciu pretrenowanych sieci CNN pod względem dokładności klasyfikacji, liczby parametrów i szybkości inferencji na własnym zestawie 15 zdjęć.

## 2. Metoda i implementacja
Wykorzystano PyTorch 2.14.1+cu130 oraz torchvision 0.29.1+cu130. Modele z wagami ImageNet-1K pracowały w trybie ewaluacji, bez dodatkowego treningu, z preprocessingiem właściwym dla wag. Etykiety referencyjne ustalono przed eksperymentem. Top-k oznacza odsetek zdjęć, dla których etykieta znalazła się w pierwszych k predykcjach. Pomiar obejmował sam forward, po dwóch rozgrzewkach i pięciu powtórzeniach, na GPU Tesla T4 oraz CPU z jednym wątkiem. Główne porównanie wykonano na GPU przy batch=1.

### Zestaw zdjęć
Zdjęcia pochodzą według deklaracji autora z Wikimedia Commons. Dokładne strony plików i licencje pozostają do uzupełnienia przed publikacją; nie zweryfikowano również niezależności zdjęć od ImageNet.

| Plik | Klasa referencyjna | Źródło |
|---|---|---|
| zdjecie_01.webp | minivan | Wikimedia Commons – link do uzupełnienia |
| zdjecie_02.webp | Samoyed | Wikimedia Commons – link do uzupełnienia |
| zdjecie_03.webp | wolf spider | Wikimedia Commons – link do uzupełnienia |
| zdjecie_04.webp | monastery | Wikimedia Commons – link do uzupełnienia |
| zdjecie_05.webp | pizza | Wikimedia Commons – link do uzupełnienia |
| zdjecie_06.webp | Model T | Wikimedia Commons – link do uzupełnienia |
| zdjecie_07.webp | redshank | Wikimedia Commons – link do uzupełnienia |
| zdjecie_08.webp | admiral | Wikimedia Commons – link do uzupełnienia |
| zdjecie_09.webp | castle | Wikimedia Commons – link do uzupełnienia |
| zdjecie_10.webp | bullet train | Wikimedia Commons – link do uzupełnienia |
| zdjecie_11.webp | golden retriever | Wikimedia Commons – link do uzupełnienia |
| zdjecie_12.webp | snail | Wikimedia Commons – link do uzupełnienia |
| zdjecie_13.webp | seashore | Wikimedia Commons – link do uzupełnienia |
| zdjecie_14.webp | valley | Wikimedia Commons – link do uzupełnienia |
| zdjecie_15.webp | liner | Wikimedia Commons – link do uzupełnienia |

## 3. Wyniki

| Model | Parametry | Top-1 [%] | Top-3 [%] | Top-5 [%] | GPU [ms/obraz] | Pareto |
|---|---:|---:|---:|---:|---:|---|
| AlexNet | 61,100,840 | 60.00 | 80.00 | 86.67 | 2.20 | Nie |
| VGG-16 | 138,357,544 | 80.00 | 86.67 | 93.33 | 9.05 | Nie |
| ResNet-18 | 11,689,512 | 73.33 | 86.67 | 93.33 | 2.81 | Nie |
| ResNet-50 | 25,557,032 | 80.00 | 86.67 | 93.33 | 5.72 | Tak |
| MobileNetV3-small | 2,542,856 | 66.67 | 86.67 | 86.67 | 5.06 | Tak |
| EfficientNet-B0 | 5,288,548 | 73.33 | 86.67 | 93.33 | 8.01 | Tak |

![Dokładność a liczba parametrów](figures/pareto.png)

Front Pareto tworzą MobileNetV3-small, EfficientNet-B0 i ResNet-50. Żaden z nich nie jest jednocześnie gorszy pod względem dokładności i liczby parametrów od innego badanego modelu.

### Porównanie CPU i GPU

| Model | CPU batch 1 | CPU batch 15 | GPU batch 1 | GPU batch 15 |
|---|---:|---:|---:|---:|
| AlexNet | 45.82 | 21.39 | 2.20 | 0.39 |
| VGG-16 | 493.46 | 455.67 | 9.05 | 4.87 |
| ResNet-18 | 58.45 | 57.44 | 2.81 | 0.91 |
| ResNet-50 | 137.20 | 146.40 | 5.72 | 2.92 |
| MobileNetV3-small | 9.71 | 4.82 | 5.06 | 0.34 |
| EfficientNet-B0 | 45.90 | 47.81 | 8.01 | 1.16 |

Wartości w ms/obraz.

![Czas inferencji CPU](figures/timing_cpu.png)

![Czas inferencji GPU](figures/timing_cuda.png)

## 4. Analiza i interpretacja
ResNet-50 i VGG-16 rozpoznały poprawnie 12 z 15 zdjęć. ResNet-50 potrzebuje około 5,4 razy mniej parametrów i ma krótszy czas inferencji. EfficientNet-B0 osiągnął taki sam Top-1 jak ResNet-18 (11/15), przy mniejszej liczbie parametrów, lecz był wolniejszy na GPU przy batch=1. MobileNetV3-small był najmniejszy i najszybszy na CPU. AlexNet był najszybszy na GPU przy batch=1, ale miał najniższą dokładność.

### Analiza błędów
W tabeli podano pierwszą predykcję i pozycję klasy referencyjnej w rankingu (w nawiasie).

| Zdjęcie / klasa | Model | Predykcja (pozycja) |
|---|---|---|
| zdjecie_03.webp / wolf spider | AlexNet | long-horned beetle (5) |
| zdjecie_03.webp / wolf spider | EfficientNet-B0 | wolf spider (1) |
| zdjecie_03.webp / wolf spider | MobileNetV3-small | long-horned beetle (2) |
| zdjecie_03.webp / wolf spider | ResNet-18 | wolf spider (1) |
| zdjecie_03.webp / wolf spider | ResNet-50 | wolf spider (1) |
| zdjecie_03.webp / wolf spider | VGG-16 | wolf spider (1) |
| zdjecie_08.webp / admiral | AlexNet | lycaenid (2) |
| zdjecie_08.webp / admiral | EfficientNet-B0 | lacewing (4) |
| zdjecie_08.webp / admiral | MobileNetV3-small | conch (11) |
| zdjecie_08.webp / admiral | ResNet-18 | lycaenid (5) |
| zdjecie_08.webp / admiral | ResNet-50 | lacewing (5) |
| zdjecie_08.webp / admiral | VGG-16 | lycaenid (5) |
| zdjecie_10.webp / bullet train | AlexNet | passenger car (91) |
| zdjecie_10.webp / bullet train | EfficientNet-B0 | passenger car (8) |
| zdjecie_10.webp / bullet train | MobileNetV3-small | worm fence (308) |
| zdjecie_10.webp / bullet train | ResNet-18 | passenger car (18) |
| zdjecie_10.webp / bullet train | ResNet-50 | passenger car (357) |
| zdjecie_10.webp / bullet train | VGG-16 | passenger car (11) |
| zdjecie_11.webp / golden retriever | AlexNet | borzoi (8) |
| zdjecie_11.webp / golden retriever | EfficientNet-B0 | kuvasz (2) |
| zdjecie_11.webp / golden retriever | MobileNetV3-small | kuvasz (2) |
| zdjecie_11.webp / golden retriever | ResNet-18 | Great Pyrenees (2) |
| zdjecie_11.webp / golden retriever | ResNet-50 | golden retriever (1) |
| zdjecie_11.webp / golden retriever | VGG-16 | golden retriever (1) |
| zdjecie_15.webp / liner | AlexNet | paddlewheel (2) |
| zdjecie_15.webp / liner | EfficientNet-B0 | paddlewheel (2) |
| zdjecie_15.webp / liner | MobileNetV3-small | paddlewheel (3) |
| zdjecie_15.webp / liner | ResNet-18 | paddlewheel (2) |
| zdjecie_15.webp / liner | ResNet-50 | liner (1) |
| zdjecie_15.webp / liner | VGG-16 | paddlewheel (2) |

- Pająk (03): AlexNet i MobileNet pomyliły go z chrząszczem, prawdopodobnie przez wzór odnóży i tło. Pozostałe modele wskazały klasę referencyjną jako pierwszą.
- Motyl (08): żaden model nie wskazał admiral na pierwszym miejscu. Pięć modeli umieściło tę klasę w Top-5. Podobieństwo skrzydeł różnych gatunków i niepewność etykiety mogą wyjaśniać błędy.
- Pociąg (10): żaden model nie umieścił bullet train w Top-5. Pięć modeli wskazało passenger car, co może być trafniejszym opisem regionalnego pociągu ze zdjęcia. Etykiety nie zmieniano po eksperymencie.
- Pies (11): ResNet-50 i VGG-16 rozpoznały golden retriever poprawnie. Pozostałe modele myliły jasnego psa z innymi rasami; zbliżenie głowy ogranicza widoczność sylwetki.
- Statek (15): tylko ResNet-50 wskazał liner na pierwszym miejscu, ale wszystkie modele umieściły tę klasę w Top-3.

### Wpływ sprzętu i rozmiaru paczki
GPU było szybsze od CPU dla wszystkich modeli przy batch=1. Zwiększenie batcha do 15 zmniejszyło średni czas na obraz na GPU we wszystkich modelach. MobileNetV3-small osiągnął 0,34 ms/obraz zamiast 5,06 ms/obraz, czyli około 15-krotną poprawę przepustowości. Na CPU zależność nie była monotoniczna, np. ResNet-50 przy batch=15 był wolniejszy niż przy batch=4. Wyniki dotyczą konkretnego sprzętu i samego forward; nie obejmują wczytywania ani preprocessingu.

### Ograniczenia
Zbiór jest mały: pojedyncze zdjęcie zmienia Top-1 o 6,67 p.p. Niektóre klasy referencyjne są przybliżone (np. bullet train i Model T), więc wynik mierzy zgodność z przyjętymi etykietami, a nie bezwzględną poprawność semantyczną. Nie można uogólniać rankingu na cały ImageNet ani inne urządzenia. Brak pomiaru rozrzutu czasów ogranicza ocenę stabilności.

## 5. Wnioski
1. Do zastosowań serwerowych wybrano ResNet-50: Top-1 80%, Top-5 93,33%, 25,56 mln parametrów i 5,72 ms/obraz na GPU przy batch=1. VGG-16 nie daje przewagi dokładności na tym zbiorze.
2. Do urządzeń edge wybrano MobileNetV3-small: 2,54 mln parametrów, 9,71 ms/obraz na CPU i Top-1 66,67%. Wybór wymaga potwierdzenia na docelowym urządzeniu.
3. EfficientNet-B0 jest kompromisem między rozmiarem a dokładnością, ale nie zawsze szybkością.
4. Top-5 zwiększa skuteczność względem Top-1 we wszystkich modelach. Najtrudniejsze były zdjęcia motyla i pociągu.
5. Większe paczki poprawiają przepustowość GPU, ale nie oznaczają automatycznie mniejszego opóźnienia pojedynczego żądania.

**Wykorzystanie AI:** Claude i ChatGPT wykorzystano do przygotowania kodu, opracowania analizy wyników i redakcji sprawozdania. Benchmark uruchomiono w Google Colab, a wartości w raporcie pochodzą z zapisanych wyników eksperymentu.

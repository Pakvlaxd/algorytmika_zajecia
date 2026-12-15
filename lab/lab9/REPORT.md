# Laboratorium 9 – Klasyfikacja klatek własnego nagrania gotowymi modelami

**Autor:** Michał Pakuła
**Grupa:** GL0.3
**Data:** 08.12.2026
**Wykorzystanie AI:** ChatGPT wykorzystano do przygotowania notebooka i opracowania sprawozdania na podstawie zapisanych wyników eksperymentu.

## 1. Cel ćwiczenia

Celem było porównanie klasyfikatorów ResNet-50 i MobileNetV3-Large z wagami ImageNet-1K V2 na własnym nagraniu klawiatury i myszy oraz ocena trafności top-1 i przepustowości całego potoku.

## 2. Metodyka

Film miał rozdzielczość 1280 × 720, nominalne 23,6657 FPS i 410 klatek zarówno w metadanych, jak i po dekodowaniu. Oszacowany czas wyniósł 17,325 s. Czas klatki wyznaczono jako indeks/FPS. Obliczenia wykonano na CUDA; dokładnego modelu GPU nie zapisano w wynikach.

| Początek [s] | Koniec [s] | Klasa referencyjna | Typ |
|---:|---:|---|---|
| 0 | 5 | computer keyboard | pojedynczy |
| 5 | 7 | — | przejście |
| 7 | 10 | mouse | pojedynczy |
| 10 | 12 | — | przejście |
| 12 | 17,325 | computer keyboard + mouse | wspólny |

Adnotacje zapisano przed inferencją w notebooku. Zastosowano konwersję BGR–RGB, transformacje właściwe dla wag, `model.eval()` i `torch.inference_mode()`. Przed pomiarem wykonano 10 wywołań rozgrzewkowych. Pomiar obejmował dekodowanie, preprocessing, inferencję, nanoszenie etykiet i zapis MP4. Oba modele przetwarzały ten sam film z zachowaniem rozdzielczości i nominalnego FPS.

## 3. Wyniki

| Model | Klawiatura | Mysz | Łącznie (pojedyncze ujęcia) |
|---|---:|---:|---:|
| ResNet-50 | 119/119 (100%) | 71/71 (100%) | 190/190 (100%) |
| MobileNetV3-Large | 119/119 (100%) | 71/71 (100%) | 190/190 (100%) |

![Oś czasu etykiet](figures/os_czasu.png)

| Model | N | Klatki | Wywołania | Czas [s] | Przepustowość [FPS] |
|---|---:|---:|---:|---:|---:|
| ResNet-50 | 1 | 410 | 410 | 14,744 | 27,81 |
| MobileNetV3-Large | 1 | 410 | 410 | 12,628 | 32,47 |

![Przepustowość](figures/przepustowosc.png)

Filmy wynikowe: [ResNet-50](videos/ResNet50_N1.mp4), [MobileNetV3-Large](videos/MobileNetV3_N1.mp4). Pełne predykcje: [ResNet-50](results/ResNet50_N1.csv), [MobileNetV3-Large](results/MobileNetV3_N1.csv).

## 4. Analiza wyników

W odcinkach z pojedynczym przedmiotem nie wystąpiły pomyłki. Zamiast błędów przedstawiono przykładowe klatki z przejść między ujęciami. W takich momentach zmiana kompozycji kadru może powodować zmianę etykiety, a brak jednoznacznej klasy referencyjnej uniemożliwia ocenę trafności. Próba dotyczyła dwóch przedmiotów komputerowych w jednym krótkim nagraniu.

![Przejścia – ResNet-50](figures/ResNet50_przyklady.png)

![Przejścia – MobileNetV3-Large](figures/MobileNetV3_przyklady.png)

W ujęciu wspólnym (126 klatek) ResNet-50 wskazał klawiaturę 126 razy, a MobileNetV3-Large klawiaturę 115 razy (91,27%) i mysz 11 razy (8,73%). Obie etykiety odpowiadają widocznym obiektom. Klasyfikacja całej klatki nie jest detekcją wielu obiektów.

Oba potoki przekroczyły nominalne 23,67 FPS, dlatego najmniejsze sprawdzone N wynosi 1 dla obu modeli. Nie było potrzeby testowania N=2,4,8. MobileNet osiągnął przepustowość większą o 16,76%. Pierwsze poprawne wskazanie myszy w odcinku 7–10 s wystąpiło w obu modelach w 7,014 s. Nie jest to pomiar opóźnienia na żywo ani porównanie rzadszej inferencji.

## 5. Wnioski

W tym eksperymencie MobileNetV3-Large jest korzystniejszym wyborem do przetwarzania wideo ze względu na większą przepustowość przy identycznej trafności w pojedynczych ujęciach. ResNet-50 również osiągnął tempo nagrania. Wynik 100% dotyczy wyłącznie 190 klatek z jednoznaczną referencją, a nie całego filmu ani ogólnej skuteczności modeli. Ograniczenia obejmują jeden film, dwa przedmioty, pojedynczy pomiar czasu na model oraz przybliżoną oś czasu przy potencjalnie zmiennym FPS. Pomiar offline nie gwarantuje identycznej wydajności na żywo.


# Sprawozdanie – Laboratorium 8

**Temat:** ResNet – blok rezydualny i głębokie sieci  
**Autor:** Michał Pakuła
**Grupa:** GL0.3  
**Data:** 08.12.2026
**Wykorzystanie AI:** ChatGPT wykorzystano do przygotowania kodu notebooka oraz opracowania analizy i sprawozdania na podstawie wyników treningu uruchomionego przez autora w Google Colab.

## 1. Cel ćwiczenia

Celem było zbadanie wpływu głębokości sieci oraz połączeń rezydualnych na przebieg treningu i trafność klasyfikacji obrazów FashionMNIST. Porównano trzy głębokości w dwóch wariantach: plain i residual. Dodatkowo przeanalizowano normy gradientów pierwszej warstwy oraz zestawiono architektury z ResNet-18.

## 2. Metoda i implementacja

Blok BasicBlock składał się z dwóch splotów 3 × 3, normalizacji BatchNorm i aktywacji ReLU. W wariancie plain wykorzystywano wyłącznie gałąź główną. W wariancie residual dodawano wejście do wyniku gałęzi głównej przed końcową aktywacją. Przy zmianie rozmiaru map cech lub liczby kanałów stosowano projekcję 1 × 1 z BatchNorm.

Wszystkie modele korzystały z tego samego podziału danych oraz identycznych ustawień treningu. Obrazy przekształcono do tensorów i znormalizowano (średnia 0,2860, odchylenie 0,3530).

| Ustawienie | Wartość |
|---|---|
| Zbiór | FashionMNIST, 10 klas |
| Trening / walidacja / test | 50 000 / 10 000 / 10 000 |
| Wejście | 1 × 28 × 28 |
| Epoki | 6 |
| Batch size | 128 |
| Optymalizator | Adam |
| Learning rate | 0,001 |
| Funkcja straty | CrossEntropyLoss |
| Seed | 42 |
| Środowisko | PyTorch 2.14.1+cu130, Tesla T4 |

Trafność testową wyznaczono po zakończeniu treningu. Norma gradientu wag pierwszego splotu była liczona po propagacji wstecznej, przed aktualizacją wag, i uśredniana w obrębie epoki z uwzględnieniem liczebności paczek.

## 3. Wyniki

### 3.1. Porównanie architektur

| Model | Układ bloków | Liczba bloków | Parametry | Wejście |
|---|---|---:|---:|---|
| Plain 2 | (2, 2, 2) | 6 | 172 218 | 1 × 28 × 28 |
| Residual 2 | (2, 2, 2) | 6 | 174 970 | 1 × 28 × 28 |
| Plain 4 | (4, 4, 4) | 12 | 366 650 | 1 × 28 × 28 |
| Residual 4 | (4, 4, 4) | 12 | 369 402 | 1 × 28 × 28 |
| Plain 6 | (6, 6, 6) | 18 | 561 082 | 1 × 28 × 28 |
| Residual 6 | (6, 6, 6) | 18 | 563 834 | 1 × 28 × 28 |
| torchvision ResNet-18 | (2, 2, 2, 2) | 8 | 11 689 512 | 3 × 224 × 224 |

ResNet-18 stanowi punkt odniesienia wyłącznie pod względem architektury; nie był trenowany ani oceniany na FashionMNIST.

### 3.2. Przebieg treningu

![Strata treningowa wszystkich modeli](figures/train_loss.png)

![Trafność walidacyjna](figures/validation.png)

### 3.3. Trafność testowa

| Liczba bloków | Plain | Residual | Różnica residual − plain |
|---:|---:|---:|---:|
| 6 | 91,01% | 88,24% | −2,77 p.p. |
| 12 | 90,95% | 91,18% | +0,23 p.p. |
| 18 | 88,77% | 91,25% | +2,48 p.p. |

![Trafność testowa modeli](figures/test_accuracy.png)

### 3.4. Normy gradientów – zakres dodatkowy

![Normy gradientów pierwszej warstwy](figures/gradients.png)

| Liczba bloków | Plain, epoka 6 | Residual, epoka 6 |
|---:|---:|---:|
| 6 | 0,543 | 1,481 |
| 12 | 0,592 | 0,620 |
| 18 | 0,639 | 0,483 |

## 4. Analiza i interpretacja

**Wpływ głębokości.** W rodzinie plain zwiększanie liczby bloków z 6 do 18 podniosło końcową stratę treningową z 0,1904 do 0,2757, a trafność testowa spadła z 91,01% do 88,77%. Głębszy model miał więcej parametrów, lecz w tym samym budżecie treningowym radził sobie gorzej również na danych treningowych. Jest to zgodne z trudniejszą optymalizacją głębokiej sieci, choć sześć epok nie pozwala rozstrzygnąć, czy dłuższy trening usunąłby tę różnicę.

**Połączenia rezydualne.** Dla 12 i 18 bloków wariant residual uzyskał niższą końcową stratę treningową niż plain (odpowiednio 0,1816 wobec 0,2333 oraz 0,1854 wobec 0,2757). Największą poprawę trafności testowej zaobserwowano przy 18 blokach (+2,48 p.p.). W płytkiej sieci końcowa strata obu wariantów była podobna, lecz residual osiągnął niższą trafność testową. Jego trafność walidacyjna wynosiła 91,65% w piątej epoce i 88,26% w szóstej, co pokazuje wrażliwość wyniku na moment zakończenia treningu. Nie można na tej podstawie przypisać spadku wyłącznie połączeniom skrótowym.

**Gradienty.** W płytkiej sieci residual norma gradientu pierwszego splotu była większa niż w plain we wszystkich epokach. Przy 12 blokach różnice były mniej jednoznaczne, a przy 18 blokach normy residual były mniejsze przez cały trening. Wyniki nie potwierdzają więc prostego założenia, że połączenia skrótowe zawsze zwiększają normę gradientu. W żadnym wariancie średnia norma pierwszej warstwy nie zbliżyła się do zera. Pomiar jednej warstwy nie wystarcza do stwierdzenia zanikania gradientów w całej sieci. Mimo mniejszych norm najgłębszy residual osiągnął niższą stratę i wyższą trafność niż jego odpowiednik plain.

**Rozmiar modeli.** Projekcje skrótowe zwiększyły liczbę parametrów o 2752 w każdej parze. Wszystkie badane sieci były znacznie mniejsze od standardowego ResNet-18, który ma inne szerokości warstw, wejście i liczbę klas wyjściowych. Najgłębszy residual ma około 20,7 razy mniej parametrów od tego modelu referencyjnego.

**Ograniczenia.** Eksperyment wykonano dla jednego seeda i sześciu epok. Niewielkie różnice trafności, np. 0,23 p.p. między modelami z 12 blokami, nie stanowią dowodu istotnej przewagi. Nie badano straty walidacyjnej ani gradientów wszystkich warstw, dlatego nie można jednoznacznie diagnozować przeuczenia lub zanikania gradientów. Nie wykonano dodatkowego eksperymentu na CIFAR-10.

## 5. Wnioski

1. Zwiększenie głębokości sieci plain pogorszyło końcową stratę treningową i trafność testową w zastosowanym budżecie epok.
2. Połączenia rezydualne przyniosły największą korzyść przy 18 blokach: poprawa trafności o 2,48 p.p. przy niewielkim wzroście liczby parametrów.
3. Najwyższą zaobserwowaną trafność testową uzyskał Residual 6 (91,25%), jednak jego przewaga nad Residual 4 (91,18%) jest niewielka.
4. Większa norma gradientu pierwszej warstwy nie zawsze oznacza lepszą klasyfikację. Wyniki gradientów należy interpretować razem z krzywymi uczenia.
5. W kolejnych eksperymentach warto zwiększyć liczbę epok, powtórzyć trening dla kilku seedów i zbadać gradienty na różnych głębokościach sieci.


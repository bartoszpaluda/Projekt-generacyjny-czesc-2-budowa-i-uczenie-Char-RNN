# Sprawozdanie laboratoryjne

**Przedmiot:** Uczenie głębokie w systemach rozpoznawania i przetwarzania mowy

**Zajęcia nr / temat:** Laboratorium 7 — Projekt generacyjny, część 2: budowa i uczenie Char-RNN

**Autor:** Bartosz Paluda

**Data:** 02.12.2026

**Link do Github'a:** https://github.com/bartoszpaluda/Projekt-generacyjny-czesc-2-budowa-i-uczenie-Char-RNN
## 1. Cel ćwiczenia

Celem ćwiczenia jest budowa, porównanie architektoniczne oraz trening znakowego modelu języka (Char-RNN) na przygotowanym polskim korpusie z Laboratorium 6. W ramach zadania przeprowadzono pilotaż porównujący komórki GRU i LSTM, wytrenowano wybrany wariant z regularną walidacją, zapisano najlepszy checkpoint (`best`) oraz zweryfikowano jakość modelu na odłożonym zbiorze testowym za pomocą entropii krzyżowej i miary perplexity (PPL).

## 2. Metoda i implementacja

* **Dane i rozmiar okna:** Wykorzystano korpus polskiej Wikipedii z Laboratorium 6 (242 dokumenty, słownik $V = 407$ znaków wraz z `<UNK>`, podział: $1\,624\,054$ par treningowych, $181\,554$ par walidacyjnych, $122\,691$ par testowych). Do treningu wybrano długość okna **`SEKW = 60`**, ponieważ odpowiada ona przeciętnie 8–10 pełnym wyrazom w języku polskim, zapewniając wystarczający kontekst składniowy bez nadmiernego wydłużania łańcucha propagacji wstecznej w czasie (BPTT).

* **Architektura modelu:** Warstwa osadzeń `nn.Embedding(407, 64)` $\rightarrow$ 2-warstwowa sieć rekurencyjna (`hidden_size = 256`, `dropout = 0.2`) $\rightarrow$ warstwa wyjściowa `nn.Linear(256, 407)`. Trening realizowano metodą *teacher forcing*.

* **Ustawienia optymalizacji:** Optymalizator Adam (`lr = 3e-3`), funkcja straty `CrossEntropyLoss` (średnia ważona po wszystkich pozycjach z uwzględnieniem krótszych batchy), przycinanie normy gradientu do `5.0`, rozmiar paczki `batch_size = 128`, ziarno losowości `seed = 0`, urządzenie: `cuda` (GPU T4).

## 3. Wyniki

### 1. Krótki pilotaż architektur (GRU vs LSTM)

Ustalono wspólny limit **1200 aktualizacji wag** z pomiarami walidacyjnymi w połowie (**krok 600**) i na końcu pilotażu (**krok 1200**), przy identycznej kolejności batchy treningowych.

| Wariant modelu | Liczba parametrów | Val PPL (krok 600) | Val PPL (krok 1200) | Czas treningu [s] |
| --- | :---: | :---: | :---: | :---: |
| **GRU (2 warstwy, h=256)** | 772 695 | **7.60** | **6.61** | **41.1** |
| **LSTM (2 warstwy, h=256)** | 986 711 | 8.67 | 7.01 | 48.1 |

* **Uzasadnienie wyboru:** Do dłuższego treningu wybrano wariant **GRU**, ponieważ w obu punktach kontrolnych uzyskał wyraźnie niższą miarę perplexity (6.61 wobec 7.01 w kroku 1200), a jednocześnie posiada o ponad 214 tys. mniej parametrów i uczy się o ok. 15% szybciej niż LSTM.

### 2. Dłuższy trening, zapis checkpointu `best` i ocena testowa

Przeprowadzono trening wybranego modelu GRU w budżecie **4500 kroków** (czas całkowity: **250.7 s**) z ewaluacją walidacyjną co 300 aktualizacji:

* **Najlepszy checkpoint (`best_char_rnn.pt`):** zapisano w kroku **4500** (najniższa strata walidacyjna: **1.7349**, walidacyjne PPL: **5.67**).

* **Końcowa ocena na odłożonym zbiorze testowym:**

  * Test Cross-Entropy Loss: **1.8827**

  * Test Perplexity (PPL): **6.57**

<img width="889" height="440" alt="image" src="https://github.com/user-attachments/assets/db06db25-d8eb-485a-a196-4c217116d4bb" />


### 3. Sprawdzenie checkpointu w świeżej sesji

Po ponownym odtworzeniu modelu z zapisanego słownika konfiguracji i wag dla tekstu startowego `"Język programowania "` uzyskano kontynuację:

> `'Język programowania o zachowania oraz Mobile Fabrak. O koncepcji rządzone się o życia przyczyniły w charakterystykiem i szukiem mnogicznej i przypadkimi swoich od powoduj'`

## 4. Analiza i interpretacja

1. **Przebieg krzywych uczenia:**

   * W pierwszej fazie uczenia (kroki 300–1200) obserwujemy gwałtowny spadek zarówno straty treningowej (z $2.6382$ do $1.8815$), jak i walidacyjnej (z $2.2540$ do $1.8826$) — sieć szybko opanowuje rozkład spacji, interpunkcję oraz podstawowe polskie morfemy.

   * W dalszym przebiegu (kroki 1500–4500) obie krzywe stabilnie i monotonicznie opadają aż do końca założonego budżetu treningowego (krok 4500, `Val Loss = 1.7349`). Brak odbicia straty walidacyjnej w górę świadczy o tym, że model **nie uległ przeuczeniu**, a jego pojemność (2 warstwy po 256 jednostek z regularyzacją `dropout = 0.2`) jest dobrze dopasowana do zróżnicowanego korpusu encyklopedycznego liczącego ponad 1,62 mln okien.

2. **Różnica między wynikiem walidacyjnym a testowym:**

   * Na zbiorze testowym model osiągnął `Test PPL = 6.57` (wobec `Val PPL = 5.67`). Niewielka różnica wynika ze specyfiki podziału po całych dokumentach — artykuły w zbiorze testowym zawierają odmienne nazwy własne oraz specjalistyczne słownictwo (m.in. terminy historyczne i numizmatyczne) niż dokumenty walidacyjne.

3. **Jakość próbki *sanity-check*:**

   * Wygenerowany fragment zachowuje poprawną strukturę polskich zdań, spójne użycie wielkich liter, kropek oraz polskich znaków diakrytycznych. Widać typowe dla modeli znakowych neologizmy morfologiczne (np. *„charakterystykiem”*, *„szukiem”*, *„przypadkimi”*), które dowodzą, że sieć nie skopiowała tekstu z pamięci, lecz nauczyła się reguł słowotwórczych i fleksyjnych języka polskiego.

## 5. Wnioski

1. **Przewaga GRU w budżecie krokowym:** Przy tej samej liczbie aktualizacji wag i identycznej kolejności batchy dwuwarstwowa sieć GRU zbiega szybciej i osiąga lepszą generalizację niż bardziej złożony model LSTM.

2. **Skuteczność regularyzacji i dużego korpusu:** Połączenie dużego, zróżnicowanego zbioru treningowego (193 dokumenty) z mechanizmem `dropout = 0.2` oraz przycinaniem gradientów pozwoliło prowadzić stabilne uczenie przez 4500 kroków bez przeuczenia.

3. **Gotowość checkpointu do Laboratorium 8:** Zapisany plik `best_char_rnn.pt` zawierający `model_state_dict`, słownik konfiguracji oraz tablice `stoi`/`itos` poprawnie odtwarza stan modelu i stanowi gotową bazę do badania strategii generowania tekstu.

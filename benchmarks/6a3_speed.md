# Laufzeitoptimierung von KiCad ThermalSim 6a3

## Vergleich

Der Referenzstand von master ist `7bea4ef`. Als „vorher“ dient der bereits speicheroptimierte 6a3-Stand `5e00d42`. Die [57 Einzelmessungen](6a3_speed_samples.csv) enthalten Zeiten, Iterationszahlen, Temperaturmaxima sowie Grund- und Spitzenbedarf an RAM.

| Platine / Raster in mm | Knoten | n | master s | 6a3 vorher s | 6a3 neu s | Δ zu vorher | Δ zu master |
|:--|--:|--:|--:|--:|--:|--:|--:|
| AN4867 / 0,065 | 9.136.536 | 1 | 20,574 | 21,049 | 11,819 | -43,9 % | -42,6 % |
| AN4867 / 0,10 | 3.859.224 | 3 | 5,992 | 6,609 | 3,347 | -49,3 % | -44,1 % |
| PaperNode-S3 / 0,10 | 3.419.766 | 3 | 5,627 | 7,036 | 4,450 | -36,7 % | -20,9 % |
| AN4867 / 0,20 | 964.806 | 3 | 1,130 | 1,121 | 0,460 | -58,9 % | -59,2 % |
| ESP32 RGB / 0,25 | 343.098 | 3 | 0,324 | 0,426 | 0,237 | -44,3 % | -26,8 % |
| AN4867 / 0,50 / 2 s | 155.526 | 3 | 1,153 | 0,684 | 0,550 | -19,6 % | -52,3 % |
| DC 6 A / 0,20 / 2 s | 15.402 | 3 | 3,583 | 0,205 | 0,196 | -4,4 % | -94,5 % |

Die Tabelle zeigt die tatsächliche Laufzeit des Headless-Aufrufs einschließlich Geometrieaufbereitung und Auswertung. Das Laden der Platine sowie Plots und HTML sind ausgeschlossen. Die beiden mit 2 s markierten Fälle sind zeitabhängig, alle weiteren stationär. Negative Prozentwerte bedeuten kürzere Laufzeiten. Pro Konfiguration und Version wurden n unabhängige Prozesse gestartet. Bei drei Durchläufen ist der Median angegeben. Die Einzelwerte beim feinsten Raster und kleine Zeitunterschiede sind als Orientierung zu verstehen.

## Speicher

| Platine / Raster in mm | master MiB | 6a3 vorher MiB | 6a3 neu MiB | Zusätzlich vorher MiB | Zusätzlich neu MiB |
|:--|--:|--:|--:|--:|--:|
| AN4867 / 0,065 | 661,7 | 679,3 | 600,3 | 498,0 | 423,5 |
| AN4867 / 0,10 | 386,1 | 387,0 | 347,9 | 205,9 | 171,2 |
| PaperNode-S3 / 0,10 | 410,4 | 415,8 | 387,7 | 210,7 | 187,3 |
| AN4867 / 0,20 | 239,9 | 229,2 | 213,3 | 47,9 | 36,6 |
| ESP32 RGB / 0,25 | 193,4 | 199,2 | 195,1 | 16,0 | 16,1 |
| AN4867 / 0,50 / 2 s | 221,8 | 191,8 | 186,1 | 10,6 | 9,5 |
| DC 6 A / 0,20 / 2 s | 236,4 | 181,5 | 177,7 | 5,1 | 5,5 |

Die ersten drei Werte sind die gesamten Prozessspitzen (Linux VmHWM). Der zusätzliche Bedarf ist die Differenz zum bereits geladenen Prozess direkt vor der Simulation (VmRSS). Die Speicherverwaltung und wiederverwendete Speicherseiten können insbesondere bei kleinen Platinen die Differenz beeinflussen. Bei keinem Test war am Ende Prozessspeicher ausgelagert.

## Kontrolle der Rechenergebnisse

| Platine / Raster in mm | PCG vorher | PCG neu | Tmax vorher °C | Tmax neu °C | Δ Tmax in K | Größte Zellabweichung in K |
|:--|--:|--:|--:|--:|--:|--:|
| AN4867 / 0,065 | 138 | 82 | 138,386723 | 138,386723 | 9.07e-09 | 1.02e-05 |
| AN4867 / 0,10 | 102 | 52 | 138,361407 | 138,361407 | 9.29e-09 | 1.58e-05 |
| PaperNode-S3 / 0,10 | 106 | 66 | 107,884885 | 107,884885 | 3.73e-08 | 5.02e-06 |
| AN4867 / 0,20 | 66 | 32 | 138,486311 | 138,486311 | 3.41e-08 | 1.53e-05 |
| ESP32 RGB / 0,25 | 60 | 28 | 42,574089 | 42,574089 | 1.54e-08 | 6.50e-07 |
| AN4867 / 0,50 / 2 s | 1,86 | 1,38 | 133,277476 | 133,277661 | 1.85e-04 | 1.69e-03 |
| DC 6 A / 0,20 / 2 s | 2,26 | 2,08 | 36,114055 | 36,114043 | 1.19e-05 | 1.89e-04 |

PCG steht für das vorkonditionierte Verfahren der konjugierten Gradienten. Für die transienten Läufe sind die durchschnittlichen Iterationen pro Zeitschritt angegeben. Die höchste Temperatur bezieht sich auf den Endzustand. Die letzte Spalte stammt aus separaten Läufen mit vier OpenMP-Threads, in denen das vollständige dreidimensionale Temperaturfeld beider 6a3-Stände elementweise verglichen wurde. Diese Läufe sind von der Zeitmessung getrennt. Rundungsfehler und andere Iterationsfolgen führen bei gleicher Abbruchtoleranz zu kleinen Differenzen. Der Vergleich prüft numerische Übereinstimmung. Eine physikalische Validierung mit realen Temperaturmessungen ist davon unabhängig.

## Änderungen

- Bei der Vergröberung für den Vorkonditionierer wird der größere Abstand der Zellzentren in der Platinenebene berücksichtigt. Das reduziert die Iterationszahl. Die Leitwerte des ursprünglichen feinen Gitters, vertikale Leitwerte, Randbedingungen und Abbruchtoleranzen bleiben unverändert.
- Der native Solver übernimmt die Korrektur aus dem vorhandenen Mehrgitterpuffer direkt in die PCG-Suchrichtung. Skalarprodukt und Suchrichtung bleiben in doppelter Genauigkeit. Für den stationären Startwert wird ein vorhandener Puffer wiederverwendet.
- Ein nativer Algorithmus verfolgt nur die jeweils aktiven Polygonkanten beim Füllen von Kupferflächen und Konturen. Die Randkonventionen bleiben erhalten. Bei älteren Bibliotheken greifen die bisherigen Routinen.

## Messaufbau

Linux, AMD Ryzen 5 5500, GCC 16.2 im Release-Modus mit AVX2, FMA und OpenMP. Die drei Versionen wurden nacheinander mit jeweils eigener nativer Bibliothek, sechs OpenMP-Threads und einem OpenBLAS-Thread ausgeführt. Bei drei Wiederholungen wechselte die Reihenfolge zyklisch. Das [Messprogramm](compare_revisions.py) und die [Testfälle](6a3.md) entsprechen dem vorigen Vergleich. Die aktuelle Messreihe hat alle drei Versionen neu gemessen.

- AN4867 mit 5 W an U1.37, 115 °C Umgebung und thermischem Pad.
- PaperNode-S3 mit 0,75 W an U2.17 sowie ESP32 RGB mit 0,1 W an U2.1, jeweils bei 25 °C.
- Synthetischer Strompfad mit 6 A, 20 mm Länge und 1 mm Leiterbahnbreite. Der große Zeitunterschied zu master in diesem Fall geht überwiegend auf die bereits vor dieser Optimierung geänderte Rückkopplung zurück.

Einzelmessung aus dem Work-Verzeichnis nach dem Release-Build im jeweiligen Checkout mit KiCads Python-Umgebung.

```bash
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
python -B KiCad_Thermal_Sim6a3/benchmarks/compare_revisions.py KiCad_Thermal_Sim6a3 an .1
```

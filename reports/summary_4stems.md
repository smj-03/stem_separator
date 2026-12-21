# Porównanie modeli separacji (4stems)

## Mediana SDR dla poszczególnych ścieżek (MUSDB18-HQ)

| Model | SDR drums (dB) | SDR bass (dB) | SDR other (dB) | SDR vocals (dB) | Średni SDR (dB) |
| --- | --- | --- | --- | --- | --- |
| mdx_extra | 11.58 | 11.61 | 7.80 | 9.24 | 10.06 |
| htdemucs_ft | 10.11 | 10.35 | 6.31 | 9.18 | 8.99 |
| htdemucs | 10.06 | 9.74 | 6.47 | 8.96 | 8.81 |
| mdx-b | 9.76 | 7.26 | 6.92 | 9.40 | 8.34 |
| mdx-a | 6.40 | 7.61 | 5.70 | 9.05 | 7.19 |
| umxl | 7.17 | 5.92 | 5.06 | 7.07 | 6.30 |
| umxhq | 5.79 | 4.97 | 4.31 | 6.23 | 5.32 |
| spleeter-4stems | 5.56 | 4.66 | 4.32 | 6.08 | 5.15 |

## Średnie metryki jakości (mediana po utworach, średnia po ścieżkach)

| Model | SDR (dB) | SIR (dB) | SAR (dB) | ISR (dB) | SI-SDR (dB) |
| --- | --- | --- | --- | --- | --- |
| mdx_extra | 10.06 | 16.18 | 8.20 | 15.35 | 9.99 |
| htdemucs_ft | 8.99 | 14.83 | 7.04 | 13.63 | 8.80 |
| htdemucs | 8.81 | 14.19 | 6.76 | 13.46 | 8.52 |
| mdx-b | 8.34 | 14.59 | 6.59 | 13.10 | 8.19 |
| mdx-a | 7.19 | 13.07 | 5.39 | 10.43 | 6.67 |
| umxl | 6.30 | 10.60 | 5.68 | 11.02 | 5.65 |
| umxhq | 5.32 | 8.59 | 4.47 | 9.95 | 4.39 |
| spleeter-4stems | 5.15 | 10.31 | 4.35 | 9.97 | 4.24 |

## Wydajność i zużycie zasobów

| Model | Urządzenie | Utwory | RTF | Śr. czas / utwór (s) | Szczyt RAM (MB) | Szczyt VRAM (MB) |
| --- | --- | --- | --- | --- | --- | --- |
| mdx_extra | cuda | 50 | 0.144 | 35.9 | 9377 | 3394 |
| htdemucs_ft | cuda | 50 | 0.230 | 57.4 | 6905 | 742 |
| htdemucs | cuda | 50 | 0.058 | 14.4 | 5219 | 822 |
| mdx-b | cuda | 50 | 0.113 | 28.2 | 7755 | 1040 |
| mdx-a | cuda | 50 | 0.109 | 27.1 | 7766 | 2203 |
| umxl | cuda | 50 | 0.062 | 15.6 | 7983 | 2110 |
| umxhq | cuda | 50 | 0.037 | 9.3 | 7804 | 2018 |
| spleeter-4stems | cpu | 50 | 0.097 | 24.3 | 14138 | — |


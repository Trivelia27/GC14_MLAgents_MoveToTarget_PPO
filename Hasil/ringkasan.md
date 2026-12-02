# Ringkasan Perbandingan Training A vs B

Dihasilkan otomatis oleh `tools/analyze.py`.

## Training (TensorBoard, rata-rata 5 summary terakhir)

| Metrik | A - Baseline (DP 5) | B - Decision Period 10 |
|---|---|---|
| Waktu training total (menit) | 7.6 | 11.5 |
| Cumulative reward akhir | 0.952 | 0.952 |
| Success rate akhir (%) | 100.0 | 100.0 |
| Fall rate akhir (%) | 0.0 | 0.0 |
| Physics step ke target | 50.1 | 52.8 |
| Episode Length (keputusan) | 9.0 | 4.3 |
| Step pertama success rate >= 95% | 50000 | 50000 |
| Menit sampai success rate >= 95% (perkiraan) | 0.6 | 0.7 |
| Step pertama reward >= 0.9 | 100000 | 100000 |

## Evaluasi Inference Only (skenario seed sama untuk kedua model)

| Metrik | A - Baseline (DP 5) | B - Decision Period 10 |
|---|---|---|
| Jumlah episode | 1000 | 1000 |
| Success rate (%) | 100.0 | 100.0 |
| Fall rate (%) | 0.0 | 0.0 |
| Timeout rate (%) | 0.0 | 0.0 |
| Mean reward per episode | 0.950 | 0.950 |
| Physics step ke target (rata-rata) | 50.4 | 50.5 |
| Physics step ke target (std) | 11.7 | 11.8 |
| Path efficiency (jarak lurus / jarak tempuh) | 0.997 | 0.997 |
| Perubahan aksi per keputusan (|da|) | 0.417 | 0.427 |

## Evaluasi Moving Target (target pindah acak tiap 30 physics step)

| Metrik | A - Baseline (DP 5) | B - Decision Period 10 |
|---|---|---|
| Jumlah episode | 1000 | 1000 |
| Success rate (%) | 84.5 | 87.2 |
| Fall rate (%) | 0.0 | 0.0 |
| Timeout rate (%) | 15.5 | 12.8 |
| Mean reward per episode | 0.607 | 0.646 |
| Physics step ke target (rata-rata) | 190.5 | 185.6 |
| Perubahan aksi per keputusan (|da|) | 0.503 | 0.518 |

## Grafik

![grafik_cumulative_reward.png](grafik_cumulative_reward.png)
![grafik_cumulative_reward_awal.png](grafik_cumulative_reward_awal.png)
![grafik_success_rate.png](grafik_success_rate.png)
![grafik_fall_rate.png](grafik_fall_rate.png)
![grafik_steps_to_target.png](grafik_steps_to_target.png)
![grafik_episode_length.png](grafik_episode_length.png)
![grafik_entropy.png](grafik_entropy.png)
![grafik_reward_vs_waktu.png](grafik_reward_vs_waktu.png)
![grafik_evaluasi.png](grafik_evaluasi.png)
![grafik_evaluasi_moving.png](grafik_evaluasi_moving.png)

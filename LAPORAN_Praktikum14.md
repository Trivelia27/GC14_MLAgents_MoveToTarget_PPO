# Laporan Praktikum 14 — Reinforcement Learning
## Training Intelligent Agent dengan Unity ML-Agents (PPO)

**Kelompok:** `<nama kelompok>`

| Nama | NRP |
|---|---|
| `Triana Velia Hutabalian` | `5025231190` |
| `Lailatul Annisa Fitriana1` | `5025231202` |
| `Rafaela Shyra Ashma' Ramadhani` | `5025231217` |

**Link video demo:** `<link YouTube>`

---

## 1. Lingkungan

| Item | Versi |
|---|---|
| Unity | 6000.0.83f1, Built-in Render Pipeline |
| Package | `com.unity.ml-agents` 4.0.2, `com.unity.ai.inference` 2.6.1 |
| Python | conda env `mlagents`: Python 3.10.12, PyTorch 2.2.2+cu121, mlagents 1.2.0.dev0 (Release 23), numpy 1.23.5 |
| Hardware | NVIDIA GeForce RTX 2050 4 GB (training memakai CUDA) |
| Project | `GC14_MLAgents_MoveToTarget_PPO`, scene `MLAgents_MoveToTarget`, Behavior Name `MoveToTarget` |

## 2. Training Environment

- **Ground**: platform 10 × 10 m bergrid tanpa dinding dengan tepi biru menyala. Keluar dari platform berarti jatuh.
- **Agent**: kubus 0.8 m (biru) dengan `Rigidbody` (mass 1, linear damping 1.5, rotasi dikunci) dan `BoxCollider`
  dengan physics material tanpa gesekan, sehingga gerak murni dari gaya + damping.
- **Target**: `SphereCollider` *trigger* diameter 1 m; tampilannya orb kuning melayang di atas pad hijau.
- **Parallel Training Areas (opsional)**: `AreaReplicator` menggandakan area menjadi 16 (grid 4×4) di build
  training/evaluasi; di Editor hanya 1 area.
- **Visualisasi untuk demo** (tidak memengaruhi fisika/observasi; dibuktikan evaluasi ulang 1000/1000 episode identik):
  HUD uGUI (bar observation & action, reward, progres episode, success rate, sparkline reward), toast hasil episode,
  lantai berkedip + partikel saat sukses/jatuh, visor agent menghadap arah gerak + trail, garis observasi
  (arah & jarak ke target, vektor velocity), 4 mode kamera (`C`), slow motion (`-`/`+`), klik lantai untuk memindah target.

## 3. Desain Reinforcement Learning (`MoveToTargetAgent.cs`)

**Observation — 5 nilai vektor** (`CollectObservations`)

| # | Nilai | Normalisasi |
|---|---|---|
| 1 | arah relatif target sumbu X | komponen X vektor satuan agent→target (−1..1) |
| 2 | arah relatif target sumbu Z | komponen Z vektor satuan agent→target (−1..1) |
| 3 | jarak ke target | jarak / 14.15 (diagonal arena), 0..1 |
| 4 | velocity agent X | v.x / 8, di-clamp −1..1 |
| 5 | velocity agent Z | v.z / 8, di-clamp −1..1 |

Observasi dihitung dalam koordinat lokal area, sehingga sama untuk ke-16 area paralel. Velocity penting agar agent
bisa "mengerem": tanpa velocity, agent tidak tahu sedang meluncur ke arah tepi.

**Action — 2 continuous** (`OnActionReceived`): Move X dan Move Z di rentang −1..+1, diterapkan sebagai
`Rigidbody.AddForce(new Vector3(x, 0, z) * 12)`.

**Reward**

| Kondisi | Reward | Implementasi |
|---|---|---|
| Mencapai target | +1.0 | `OnTriggerEnter` dengan collider target → `AddReward(+1)`, `EndEpisode()` |
| Jatuh dari arena | −1.0 | posisi lokal y < −1 → `AddReward(−1)`, `EndEpisode()` |
| Step penalty | −0.001 | setiap step (setiap `OnActionReceived`) |

**Episode**: berakhir saat mencapai target, jatuh, atau `MaxStep = 500`. `OnEpisodeBegin` me-reset
`linearVelocity`/`angularVelocity` lalu mengacak posisi Agent dan Target di [−4, 4]² dengan jarak minimal 2.5 m.

**Konfigurasi komponen**: Behavior Parameters (Vector Observation Space 5, Stacked 1, Continuous Actions 2,
Behavior Type Default), Decision Requester (Decision Period 5, Take Actions Between Decisions aktif).
Nilai `step_penalty`, `decision_period`, dan `max_step` juga dibaca dari `environment_parameters` YAML,
sehingga Training A dan B memakai build yang sama.

## 4. Heuristic Testing

Mode **Heuristic Only** (menu *GC14 → Mode → Heuristic Only*): WASD/panah menggerakkan agent, HUD menampilkan
observation, action, cumulative reward, dan statistik episode. Selain uji manual, dibuat **self-test otomatis**
(`-gc14selftest`) yang menjalankan heuristic terprogram dan memeriksa hasilnya
(`Hasil/heuristic_selftest.txt`):

| Uji | Hasil |
|---|---|
| Gerak ke target → Success, reward = +1 + steps × (−0.001) | PASS (contoh: 29 step, reward 0.971) |
| Keluar dari tepi → Fall, reward = −1 + steps × (−0.001) | PASS (contoh: 80 step, reward −1.080) |
| Diam → Timeout tepat di MaxStep 500, reward −0.500 | PASS |
| Velocity ter-reset di awal episode (termasuk setelah jatuh) | PASS (speed step pertama 0.0000) |
| Posisi Agent & Target acak tiap episode | PASS (8 pasang posisi berbeda dari 8 episode) |

Self-test ini menemukan dua bug yang sudah diperbaiki: (1) reset paksa Academy sebelum step pertama sempat
tercatat sebagai "timeout 0 step"; (2) gaya `AddForce` dari step saat agent jatuh "bocor" ke episode baru
(kecepatan awal 0.30 m/s). Sekarang pengecekan jatuh dilakukan sebelum gaya diberikan.

## 5. Training PPO

Hyperparameter sama untuk A dan B (`config/MoveToTarget_A.yaml`, `config/MoveToTarget_B.yaml`):
`batch_size 512`, `buffer_size 10240`, `learning_rate 3e-4` (linear), `beta 5e-3`, `epsilon 0.2`, `lambd 0.95`,
`num_epoch 3`, 2 layer × 128 unit, `gamma 0.99`, `time_horizon 64`, `max_steps 500000`, `summary_freq 10000`.

Perintah (lihat `Train.ps1`):

```
mlagents-learn config/MoveToTarget_A.yaml --run-id=A_Baseline --env=Builds/MoveToTarget/MoveToTarget.exe --no-graphics
mlagents-learn config/MoveToTarget_B.yaml --run-id=B_DecisionPeriod10 --env=Builds/MoveToTarget/MoveToTarget.exe --no-graphics
```

| Eksperimen | Step Penalty | Decision Period | Observation | Max Step |
|---|---|---|---|---|
| **A — Baseline** | −0.001 | **5** | 5 | 500 |
| **B — Modified** | −0.001 | **10** | 5 | 500 |

### Perkembangan reward dan perilaku

| Trainer step | A: reward / sukses / jatuh | B: reward / sukses / jatuh |
|---|---|---|
| 10 000 | −0.674 / 4.6% / 27.5% | −0.783 / 6.1% / 47.0% |
| 30 000 | +0.236 / 64.5% / 4.3% | +0.085 / 53.7% / 9.6% |
| 50 000 | +0.743 / 96.2% / 1.3% | +0.718 / 95.0% / 2.0% |
| 100 000 | +0.907 / 100% / 0% | +0.904 / 100% / 0% |
| 200 000 | +0.943 / 100% / 0% | +0.943 / 100% / 0% |
| 500 000 | +0.952 / 100% / 0% | +0.952 / 100% / 0% |

Pengamatan perilaku: di awal agent bergerak acak. Sebagian besar episode habis waktu (timeout) dan banyak yang
jatuh. Sekitar 30–50 ribu step agent sudah "menemukan" target, tetapi jalannya masih berbelok dan lambat
(±200–300 physics step). Setelah 100 ribu step semua episode sukses, dan sisa training dipakai untuk
**mempercepat** gerak (physics step ke target turun dari ±95 ke ±50). Ini terlihat di
`grafik_steps_to_target.png`, walaupun cumulative reward hanya naik sedikit (0.907 → 0.952), karena selisih
45 step hanya bernilai 0.045 reward. Inilah alasan perilaku perlu diamati langsung, tidak hanya dari reward.

Grafik: `Hasil/grafik_cumulative_reward.png`, `grafik_cumulative_reward_awal.png`, `grafik_success_rate.png`,
`grafik_fall_rate.png`, `grafik_steps_to_target.png`, `grafik_episode_length.png`, `grafik_entropy.png`,
`grafik_reward_vs_waktu.png`.

## 6. Export ONNX dan Inference

`mlagents-learn` menghasilkan `results/<run>/MoveToTarget.onnx`, yang disalin ke `Assets/Models/MoveToTarget_A.onnx`
dan `MoveToTarget_B.onnx`. Di Unity: *GC14 → Mode → Inference Only - Model A* mengisi Behavior Parameters
(Behavior Type = **Inference Only**, Model = MoveToTarget_A). Agent berjalan tanpa Python trainer.
Saat Play, tombol `T` memindah target, `R` me-reset episode, dan `1`/`2` mengganti model A/B.

**Evaluasi otomatis**: build dijalankan dalam mode Inference Only (`-gc14eval A|B`) selama 1000 episode per model.
Posisi awal diambil dari urutan acak ber-*seed* yang sama, sehingga kedua model diuji pada skenario yang identik.

| Metrik (1000 episode, target diam) | A — DP 5 | B — DP 10 |
|---|---|---|
| Success rate | **100.0%** | **100.0%** |
| Fall / Timeout | 0% / 0% | 0% / 0% |
| Mean reward per episode | 0.950 | 0.950 |
| Physics step ke target (rata-rata ± std) | 50.4 ± 11.7 | 50.5 ± 11.8 |
| Path efficiency (displacement / jarak tempuh) | 0.997 | 0.997 |
| Perubahan aksi per keputusan Σ\|Δa\| | 0.417 | 0.427 |

**Uji tambahan — Moving Target (opsional)**: target berpindah ke posisi acak setiap 30 physics step (0.6 detik).
Model tetap model yang sama; tidak dilatih ulang.

| Metrik (1000 episode, target pindah tiap 30 step) | A — DP 5 | B — DP 10 |
|---|---|---|
| Success rate | 84.5% | 87.2% |
| Fall rate | 0% | 0% |
| Timeout rate | 15.5% | 12.8% |
| Mean reward per episode | 0.607 | 0.646 |
| Physics step ke target (rata-rata) | 190.5 | 185.6 |

Grafik: `Hasil/grafik_evaluasi.png`, `Hasil/grafik_evaluasi_moving.png`. Tabel lengkap: `Hasil/ringkasan.md`.

## 7. Perbandingan Training A vs B

| Aspek | A — Decision Period 5 | B — Decision Period 10 |
|---|---|---|
| Waktu training (500k step) | **7.6 menit** | 11.5 menit (+51%) |
| Cumulative reward akhir | 0.952 | 0.952 |
| Success rate (training akhir / evaluasi) | 100% / 100% | 100% / 100% |
| Step ke target (evaluasi) | 50.4 | 50.5 |
| Jatuh di awal training (10k step) | 27.5% | 47.0% |
| Keputusan per detik saat inference | 10 | 5 |

**Analisis pengaruh decision period:**

1. **Waktu training lebih lama di B.** ML-Agents menghitung `max_steps` dalam *keputusan*, bukan physics step.
   Dengan decision period 10, setiap keputusan mensimulasikan 10 physics step (A hanya 5), sehingga untuk
   500 ribu step B mensimulasikan dua kali lebih banyak fisika. Waktu tidak naik dua kali lipat (+51%) karena
   biaya update PPO per step sama. Episode Length di TensorBoard juga memperlihatkan hal ini: A ±9 keputusan,
   B ±4.3 keputusan, padahal keduanya sama-sama ±50 physics step.
2. **Kecepatan belajar per step hampir sama.** Keduanya mencapai success rate ≥ 95% di sekitar 50 ribu step dan
   reward ≥ 0.9 di 100 ribu step. Grafik reward terhadap waktu nyata juga hampir berimpit, karena konvergensi
   terjadi di menit pertama. Sisa waktu B yang lebih panjang terjadi setelah kebijakan sudah stabil.
3. **B lebih sering jatuh di awal** (47% vs 27.5% di 10 ribu step). Aksi acak di awal ditahan selama 10 step
   (0.2 detik), sehingga dorongan acak lebih panjang dan agent lebih mudah terlempar keluar arena sebelum sempat
   mengoreksi.
4. **Kualitas akhir sama.** Pada tugas ini (target diam, arena kecil) 5 keputusan per detik sudah cukup:
   success rate, step ke target, dan path efficiency praktis identik. Kebijakan optimalnya sederhana
   (dorong penuh ke arah target), sehingga reaksi yang lebih jarang tidak merugikan.
5. **Target bergerak** membuat tugas jauh lebih sulit untuk kedua model (±13–16% timeout, karena target terus
   pindah sebelum tercapai). Selisih success rate B − A = 2.7 poin persen dengan galat baku ±1.6 poin
   (z ≈ 1.7, p ≈ 0.08), sehingga **tidak signifikan** pada α = 5%. Artinya, decision period 10 juga tidak
   terbukti lebih buruk dalam bereaksi pada interval perpindahan 0.6 detik.
6. **Kestabilan gerak**: perubahan aksi per keputusan hampir sama (0.42 vs 0.43), tetapi B membuat keputusan
   setengah lebih jarang. Akibatnya sinyal kontrol B berubah lebih jarang per detik, dan biaya inference
   juga setengahnya.

**Kesimpulan eksperimen:** untuk tugas Move To Target, menaikkan decision period dari 5 ke 10 **tidak
mengubah kualitas perilaku akhir**, tetapi **menambah waktu training ±51%** dan membuat agent lebih sering
jatuh di fase awal eksplorasi. Baseline (A) adalah pilihan yang lebih efisien untuk training, sedangkan
decision period 10 cocok jika biaya inference per frame perlu ditekan.

## 8. Checklist Target Keberhasilan

| Target | Bukti |
|---|---|
| Agent dapat dikendalikan dalam Heuristic Only | menu Mode → Heuristic Only (WASD), `Hasil/heuristic_selftest.txt` ALL PASS |
| Agent & target berpindah posisi tiap episode | `OnEpisodeBegin`, self-test (8/8 pasang posisi berbeda) |
| Training PPO berhasil | `results/A_Baseline`, `results/B_DecisionPeriod10`, `Hasil/logs/train_*.log` |
| Perkembangan reward & perilaku dapat diamati | TensorBoard (`.\Train.ps1 -TensorBoard`), grafik di `Hasil/` |
| Model ONNX dihasilkan | `Assets/Models/MoveToTarget_A.onnx`, `MoveToTarget_B.onnx` |
| Agent mencapai target mandiri (Inference Only) | evaluasi 1000 episode: 100% sukses (A dan B) |
| Dua konfigurasi dibandingkan & dijelaskan | bagian 7, `Hasil/ringkasan.md` |

Pengembangan opsional yang dikerjakan: **Parallel Training Areas** (16 area) dan **Moving Target**
(uji ketahanan model terhadap target yang berpindah).

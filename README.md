# GC14_MLAgents_MoveToTarget_PPO

Game Cerdas — Praktikum 14 (Reinforcement Learning). Agent belajar bergerak ke target di platform 3D
tanpa jatuh, dilatih dengan **PPO** memakai **Unity ML-Agents**.

| Item | Nilai |
|---|---|
| Unity | 6000.0.83f1 (Built-in RP), `com.unity.ml-agents` 4.0.2 (Inference Engine 2.6.1) |
| Python | env conda `mlagents` di `D:\miniconda3` (Python 3.10.12, PyTorch 2.2.2+cu121, mlagents 1.2.0.dev0) |
| Scene | `Assets/Scenes/MLAgents_MoveToTarget.unity` |
| Behavior Name | `MoveToTarget` |

## Desain RL

| Komponen | Isi |
|---|---|
| Observation (5) | arah target X, arah target Z (vektor satuan), jarak ke target / 14.15, velocity X / 8, velocity Z / 8 |
| Action (2, continuous −1..1) | Move X, Move Z → `Rigidbody.AddForce(action × 12)` |
| Reward | +1.0 mencapai target · −1.0 jatuh dari arena · −0.001 setiap step |
| Episode selesai | mencapai target, jatuh (y < −1), atau Max Step 500 |
| Randomisasi | posisi Agent & Target acak di [−4, 4]² (jarak minimal 2.5), velocity di-reset tiap episode |
| Decision Requester | Decision Period 5, Take Actions Between Decisions = on |

Script utama: `Assets/Scripts/MoveToTargetAgent.cs`. Nilai `step_penalty`, `decision_period`, `max_step`
dibaca dari `environment_parameters` di YAML, jadi satu build dipakai untuk semua eksperimen.

## Struktur

```
Assets/Scripts/   MoveToTargetAgent, AreaReplicator (parallel areas), RunController (mode, self-test, evaluasi, kontrol demo),
                  AgentHUD (uGUI), CameraRig, AgentVisual, TargetVisual, ArenaFX (visual saja, tidak memengaruhi fisika)
Assets/Editor/    ProjectBuilder (menu GC14: build scene, build player, ganti mode)
Assets/Models/    MoveToTarget_A.onnx, MoveToTarget_B.onnx (hasil training)
config/           MoveToTarget_A.yaml (baseline), MoveToTarget_B.yaml (decision period 10)
results/          output mlagents-learn (TensorBoard, checkpoint, .onnx)
Hasil/            self-test heuristic, CSV evaluasi, grafik, ringkasan.md, log training
tools/analyze.py  grafik + tabel perbandingan A vs B
Train.ps1         jalankan training dengan env conda
```

## Cara pakai

**Kontrol saat Play** (Editor atau build):

| Tombol | Fungsi |
|---|---|
| WASD / panah | gerak (Heuristic) |
| `H` / `1` / `2` | Heuristic / Inference Model A / Inference Model B (statistik HUD di-reset) |
| `T` / klik lantai | pindahkan target (acak / ke titik yang diklik) |
| `R` | reset episode |
| `C` | kamera: Overview → Follow → Top-down → Semua area |
| `V` | garis observasi (biru putus = arah & jarak ke target, oranye = velocity) |
| `-` / `+` | kecepatan simulasi x0.25 … x4 |
| `Tab` | sembunyikan / tampilkan HUD |

Demo langsung dari build: `Builds\MoveToTarget\MoveToTarget.exe -gc14demo A` (atau `B` / `H`), tambah `-gc14areas 1` untuk satu arena.

**1. Heuristic Only (uji keyboard).** Buka scene, menu **GC14 → Mode → Heuristic Only**, tekan Play.
HUD menampilkan observation & action (bar), reward, episode, success rate, dan toast TARGET TERCAPAI / JATUH / MAX STEP.
Tanpa mengubah mode pun, Play tanpa trainer & tanpa model otomatis jatuh ke heuristic.

**2. Training PPO.** Dari PowerShell di folder project:

```powershell
.\Train.ps1 -Run A          # pakai build, 16 area paralel, tanpa grafis (~7 menit)
.\Train.ps1 -Run B
.\Train.ps1 -Run A -Editor -RunId A_Editor  # cara di video: tunggu "Listening on port 5004" lalu Play di Unity (mode Default)
.\Train.ps1 -Run A -Watch -RunId A_Video    # build dengan jendela grafis untuk direkam (C = lihat 16 area)
# -RunId membuat run terpisah: hasil resmi A_Baseline / B_DecisionPeriod10 dan Assets\Models tidak tertimpa
.\Train.ps1 -TensorBoard    # grafik di http://localhost:6006
```

Atau manual seperti di video (Anaconda PowerShell Prompt):

```
conda activate mlagents
cd D:\Unity\GC14_MLAgents_MoveToTarget_PPO
mlagents-learn config/MoveToTarget_A.yaml --run-id=A_Baseline --env=Builds/MoveToTarget/MoveToTarget.exe --no-graphics
```

`Train.ps1` menyalin `results/<run>/MoveToTarget.onnx` ke `Assets/Models/MoveToTarget_<A|B>.onnx`.

**3. Inference Only.** Menu **GC14 → Assign Trained Models**, lalu **GC14 → Mode → Inference Only - Model A**
(atau B), tekan Play. Saat Play: `1` = model A, `2` = model B, `H` = heuristic, `T` / klik = pindah target.

**4. Evaluasi & grafik.**

```powershell
Builds\MoveToTarget\MoveToTarget.exe -batchmode -nographics -gc14eval A -gc14episodes 1000 -gc14out Hasil\eval_A.csv
Builds\MoveToTarget\MoveToTarget.exe -batchmode -nographics -gc14eval B -gc14episodes 1000 -gc14out Hasil\eval_B.csv
D:\miniconda3\envs\mlagents\python.exe tools\analyze.py
```

Self-test heuristic otomatis (seek / jatuh / diam):
`Builds\MoveToTarget\MoveToTarget.exe -batchmode -nographics -gc14selftest -gc14areas 1 -gc14out Hasil\heuristic_selftest.txt`

**Membangun ulang dari nol:** menu **GC14 → 1. Build Scene** lalu **GC14 → 2. Build Player**
(batch: `-executeMethod GC14.EditorTools.ProjectBuilder.BuildAllBatch`).

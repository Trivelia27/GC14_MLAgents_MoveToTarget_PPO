# Naskah Video Demo — Praktikum 14 (ML-Agents Move To Target, PPO)

## 0. Pembukaan (±20 detik)
> "Kami kelompok ..., anggota ... . Ini Praktikum 14 Reinforcement Learning: agent belajar bergerak menuju target di arena 3D tanpa jatuh, memakai Unity ML-Agents dengan algoritma PPO."

## 1. Training environment, Agent, dan Target (±1 menit)
Tunjukkan di Unity (Scene view + Hierarchy):
- **TrainingArea**: Ground 10×10 m bergrid tanpa dinding; tepi biru menyala menandai batas, keluar dari situ berarti jatuh.
- **Agent** (kubus biru dengan visor yang menghadap arah gerak dan jejak/trail): klik, lalu tunjukkan Inspector: **Rigidbody** (rotasi dikunci, linear damping 1,5), **Box Collider** (tanpa gesekan), **Behavior Parameters** (Behavior Name `MoveToTarget`, Vector Observation Space Size 5, Continuous Actions 2), **Move To Target Agent** (Max Step 500), **Decision Requester** (Decision Period 5).
- **Target** (orb kuning melayang di atas pad hijau): Sphere Collider **Is Trigger**.
- **AreaReplicator**: saat training dari build, arena digandakan menjadi 16 (Parallel Training Areas).
> "Agent bergerak dengan physics: aksinya berupa gaya AddForce pada Rigidbody, bukan teleport."

## 2. Penjelasan Observation, Action, Reward, Episode (±1,5 menit)
Buka `Assets/Scripts/MoveToTargetAgent.cs` dan tunjukkan method berikut satu per satu:
- `CollectObservations`: 5 nilai, yaitu arah target X, arah target Z, jarak ke target (dibagi diagonal arena), velocity X, velocity Z.
- `OnActionReceived`: 2 continuous action Move X / Move Z (−1..+1) menjadi gaya AddForce. Step penalty −0,001 setiap step. Jatuh (Y < −1) memberi −1 lalu EndEpisode.
- `OnTriggerEnter`: menyentuh target memberi +1 lalu EndEpisode.
- `OnEpisodeBegin`: velocity direset ke nol, posisi agent & target diacak (jarak minimal 2,5 m).
- `Heuristic`: WASD / panah.
- Buka `config/MoveToTarget_A.yaml`: bagian `environment_parameters` (step_penalty, decision_period, max_step) dibaca oleh agent saat training.
> "Episode berakhir ketika agent mencapai target, jatuh dari arena, atau mencapai batas 500 step."

## 3. Heuristic Only (±1 menit)
- Menu **GC14 → Mode → Heuristic Only** (Behavior Type di Inspector berubah menjadi Heuristic Only). Tekan **Play**.
- Gerakkan dengan WASD. Tunjukkan HUD: panel kiri berisi 5 observation dan 2 action dengan bar yang bergerak live; panel kanan berisi reward step ini (−0,0010), cumulative reward, dan progres step x/500.
- Tunjukkan garis di arena: garis biru putus-putus = arah & jarak ke target, panah oranye = velocity. Itulah yang "dilihat" agent.
- Sentuh target: muncul **"TARGET TERCAPAI"**, lantai berkedip hijau dengan partikel, dan posisi agent & target **berpindah** (episode baru).
- Sengaja keluar dari tepi: muncul **"JATUH DARI ARENA"**, lantai berkedip merah, reward episode sekitar −1.
- (Opsional) diam saja sampai 500 step: muncul **"MAX STEP TERCAPAI"** dengan reward −0,5.
- Tunjukkan `Hasil/heuristic_selftest.txt`: uji otomatis gerak ke target, jatuh, timeout, reset velocity, dan randomisasi, semuanya PASS.
> "Movement, collision, reward, dan reset episode berjalan dengan benar."
- Stop Play, lalu menu **GC14 → Mode → Default**.

## 4. Proses training & perkembangan cumulative reward (±2 menit)
Di PowerShell pada folder project:
```
.\Train.ps1 -Run A -Watch -RunId A_Video
```
- Jendela build terbuka dan HUD menampilkan **"TRAINING (PPO)"**. Awalnya agent bergerak acak dan sering jatuh.
- Tekan **C** beberapa kali sampai kamera **"Semua area"** untuk menunjukkan 16 arena belajar bersamaan.
- Tunjukkan log PowerShell `Step: 10000 ... Mean Reward: -0.67` yang terus naik ke sekitar 0,9.
- Setelah 1–2 menit tekan **Ctrl+C**. Run demo ini terpisah dan tidak menimpa hasil training utama.
- Alternatif seperti video tutorial: `.\Train.ps1 -Run A -Editor -RunId A_Editor`, tunggu "Listening on port 5004", lalu tekan Play di Unity (mode Default).

Lalu jalankan `.\Train.ps1 -TensorBoard`, buka `http://localhost:6006`, dan tunjukkan `Environment/Cumulative Reward`, `MoveToTarget/SuccessRate`, `MoveToTarget/FallRate`. Atau tunjukkan gambar `Hasil/grafik_cumulative_reward_awal.png`.
> "Pada 10 ribu step pertama reward masih −0,67: hanya 4,6% episode sukses, 27,5% jatuh, sisanya kehabisan waktu. Di 50 ribu step success rate sudah 96%. Setelah 100 ribu step semua episode sukses, dan sisa training membuat agent makin cepat: step ke target turun dari sekitar 300 menjadi 50. Training penuh 500 ribu step selesai dalam 7,6 menit dengan reward akhir 0,952."

## 5. Perbandingan Training A dan Training B (±2 menit)
Tunjukkan `config/MoveToTarget_A.yaml` vs `config/MoveToTarget_B.yaml` (yang berbeda hanya `decision_period: 5` → `10`). Lalu tunjukkan `Hasil/ringkasan.md`, `Hasil/grafik_cumulative_reward_awal.png`, dan `Hasil/grafik_evaluasi.png`.

Poin yang dibacakan:
- **Waktu training:** A 7,6 menit, B 11,5 menit (+51%), karena satu keputusan B berisi 10 step fisika, sehingga 500 ribu keputusan berarti 2× lebih banyak simulasi.
- **Cumulative reward:** keduanya berakhir di 0,952. B sedikit lebih lambat di awal (−0,78 vs −0,67 pada 10 ribu step) dan lebih sering jatuh (47% vs 27,5%), karena aksi acak ditahan 0,2 detik.
- **Success rate:** keduanya ≥ 95% di 50 ribu step, 100% di akhir training, dan 100% dari 1000 episode evaluasi Inference Only dengan skenario yang sama.
- **Efisiensi & kestabilan:** step ke target 50,4 vs 50,5, path efficiency 0,997 untuk keduanya, perubahan aksi per keputusan 0,42 vs 0,43. B hanya membuat 5 keputusan per detik (A 10), jadi inferensinya lebih hemat.
- **Uji tambahan target bergerak** (target pindah tiap 30 step): A 84,5%, B 87,2%; selisihnya tidak signifikan.
- **Kesimpulan:** pada tugas ini Decision Period 10 tidak menurunkan kualitas perilaku, tetapi training 51% lebih lama dan eksplorasi awal lebih sering jatuh. A lebih efisien untuk training, B lebih hemat saat inference.

## 6. Demo Inference Only dengan berbagai posisi target (±1,5 menit)
- Menu **GC14 → Mode → Inference Only - Model A (Baseline)**. Tunjukkan Inspector: **Behavior Type = Inference Only**, **Model = MoveToTarget_A**. Tekan Play. HUD menampilkan **"INFERENCE ONLY"** dan nama modelnya.
> "Sekarang tidak ada Python trainer yang berjalan. Agent dikendalikan sepenuhnya oleh model ONNX hasil training."
- Biarkan beberapa episode berjalan: posisi agent & target berbeda tiap episode, success rate di HUD 100%.
- **Klik lantai** di beberapa tempat, termasuk dekat **tepi dan pojok**: target pindah ke titik itu dan agent langsung berbelok tanpa jatuh. Tekan **T** untuk posisi acak, **R** untuk reset.
- Tekan **−** untuk slow motion supaya terlihat agent mengerem sebelum target, lalu **+** untuk kembali normal.
- Tekan **C** untuk kamera Follow agar gerakan terlihat dekat.
- Tekan **2** untuk model B, lalu **1** untuk kembali ke model A. Statistik di HUD di-reset setiap ganti model, jadi success rate tiap model terlihat terpisah.

## 7. Penutup (±15 detik)
> "Kesimpulannya, agent berhasil belajar mencapai target secara mandiri dengan PPO. Desain observation, action, reward, dan episode sangat menentukan perilaku agent, dan hasil training harus dinilai dari perilakunya, bukan hanya dari angka reward. Terima kasih."

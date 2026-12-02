# Naskah Demo Langsung — Praktikum 14 (ML-Agents Move To Target, PPO)

## 0. Pembukaan (±20 detik)
- **Lakukan:** Unity terbuka di scene `MLAgents_MoveToTarget`, Game view besar, Inspector terlihat di samping. Mode sudah diatur lewat **GC14 → Mode → Heuristic Only**.
> "Kami kelompok ..., anggota ... . Di Praktikum 14 ini kami melatih agent dengan Reinforcement Learning supaya bisa bergerak ke target tanpa jatuh dari arena, memakai Unity ML-Agents dan algoritma PPO. Kita langsung coba mainkan."

## 1. Main sendiri dulu — Heuristic Only (±2,5 menit)
- **Lakukan:** klik **Agent** di Hierarchy, arahkan kursor ke Inspector.
> "Ini agent-nya. Di Behavior Parameters, nama behavior MoveToTarget, observation-nya 5 angka, action-nya 2 nilai continuous, dan sekarang Behavior Type-nya Heuristic Only, artinya saya yang mengendalikan pakai keyboard. Decision Requester mengambil keputusan tiap 5 step, dan satu episode maksimal 500 step."
- **Lakukan:** tekan **Play**, lalu klik area gelap di luar arena supaya Game view aktif (jangan klik lantai, karena klik lantai memindah target).
> "Arenanya platform 10 kali 10 meter tanpa dinding. Garis biru di tepi adalah batasnya, keluar dari situ berarti jatuh. Kubus biru ini agent dengan Rigidbody, jadi dia bergerak dengan gaya fisika, bukan teleport. Bola kuning di atas pad hijau adalah target."
- **Lakukan:** tahan **D** sekitar satu detik, lalu lepas. Tunjuk panel kiri.
> "Waktu saya tekan D, action Move X jadi +1, lihat bar-nya. Akibatnya velocity X di observation ikut naik. Waktu saya lepas, action kembali 0 dan velocity turun pelan-pelan karena ada damping."
- **Lakukan:** gerakkan agent pelan-pelan mengitari target dengan WASD.
> "Dua baris teratas adalah arah ke target sumbu X dan Z, nilainya −1 sampai +1, dan berubah sesuai posisi target relatif terhadap agent. Baris ketiga jarak ke target: makin dekat makin kecil. Di arena juga terlihat: garis biru putus-putus ini arah dan jarak ke target, panah oranye ini velocity. Lima angka inilah satu-satunya yang dilihat agent."
- **Lakukan:** tunjuk panel kanan.
> "Di kanan ada reward. Setiap step agent kena penalti −0,001, jadi cumulative reward pelan-pelan turun. Ini mendorong agent supaya cepat sampai."
- **Lakukan:** arahkan agent sampai menyentuh target.
> "Sentuh target: muncul TARGET TERCAPAI, reward +1, lantai berkedip hijau, dan episode langsung selesai. Perhatikan, agent dan target langsung pindah ke posisi acak yang baru dan kecepatannya di-reset ke nol. Itu randomisasi di OnEpisodeBegin."
- **Lakukan:** tekan **T**, lalu kejar target yang pindah.
> "Tombol T memindah target ke posisi acak, dan agent tetap bisa mengejarnya."
- **Lakukan:** sengaja jalan keluar dari tepi arena.
> "Kalau keluar dari tepi, muncul JATUH DARI ARENA, reward −1, dan episode selesai."
- **Lakukan:** tekan **=** (+) dua kali sampai x4, lalu diamkan agent sampai step 500. Setelah itu tekan **−** dua kali untuk kembali ke x1.
> "Kalau agent diam saja, saya percepat empat kali. Di step 500 episode berhenti dengan MAX STEP TERCAPAI dan reward −0,5, hasil 500 kali penalti step. Jadi ada tiga cara episode berakhir: sampai target, jatuh, atau kehabisan step."
> "Movement, collision, reward, dan reset episode semuanya bekerja. Sekarang kita latih agent supaya bisa melakukan ini sendiri."
- **Lakukan:** **Stop** Play.

## 2. Melatih agent dengan PPO (±2 menit)
- **Lakukan:** menu **GC14 → Mode → Default**. Pindah ke PowerShell di folder project, jalankan:
```
.\Train.ps1 -Run A -Watch -RunId A_Video
```
> "Untuk training, Behavior Type harus Default supaya agent dikendalikan trainer Python, yaitu mlagents-learn dengan algoritma PPO. Konfigurasinya ada di file YAML: penalti step −0,001, decision period 5, max step 500, dan total 500 ribu step."
- **Lakukan:** begitu jendela game terbuka, tekan **C** sampai kamera **Semua area**.
> "Labelnya sekarang TRAINING. Supaya cepat, arena digandakan menjadi 16 dan semuanya belajar bersamaan untuk satu otak yang sama. Di awal agent bergerak acak dan banyak yang jatuh."
- **Lakukan:** pindah ke PowerShell, tunjuk baris `Step: ... Mean Reward: ...` yang terus bertambah.
> "Ini log-nya. Di 10 ribu step pertama mean reward masih sekitar −0,67: hanya 4,6% episode yang sukses dan 27,5% jatuh. Angkanya terus naik."
- **Lakukan:** setelah ±1–2 menit kembali ke jendela game, tekan **C** sampai **Overview**.
> "Sekarang agent sudah langsung menuju target. Di 50 ribu step success rate-nya sudah 96%."
- **Lakukan:** tekan **Ctrl+C** di PowerShell. Buka `Hasil/grafik_cumulative_reward_awal.png` atau TensorBoard (`http://localhost:6006`).
> "Ini grafik training penuh. Reward naik tajam di 100 ribu step pertama, lalu stabil. Training 500 ribu step selesai dalam 7,6 menit dengan reward akhir 0,952. Setelah semua episode sukses, sisa training dipakai agent untuk makin cepat: step ke target turun dari sekitar 300 menjadi 50. Hasilnya disimpan sebagai model ONNX."

## 3. Agent main sendiri — Inference Only (±1,5 menit)
- **Lakukan:** kembali ke Unity, menu **GC14 → Mode → Inference Only - Model A (Baseline)**. Tunjuk Inspector, lalu tekan **Play** dan klik area gelap.
> "Sekarang Behavior Type Inference Only dengan model MoveToTarget_A hasil training. Tidak ada Python yang berjalan, agent dikendalikan sepenuhnya oleh model ONNX."
- **Lakukan:** biarkan beberapa episode berjalan, tunjuk success rate di HUD.
> "Setiap episode posisinya berbeda, dan agent selalu langsung menuju target. Success rate-nya 100%."
- **Lakukan:** **klik lantai** di beberapa tempat: pojok, dekat tepi, tepat di belakang agent.
> "Saya bisa taruh target di mana saja dengan klik lantai, termasuk di pojok dan dekat tepi. Agent langsung berbelok dan tidak jatuh."
- **Lakukan:** tekan **−** dua kali (x0,25), lalu tekan **C** untuk kamera **Follow**.
> "Dalam slow motion terlihat agent mengerem sebelum sampai, karena dia juga memperhatikan velocity-nya sendiri."
- **Lakukan:** tekan **=** (+) dua kali untuk kembali ke x1, lalu **C** sampai **Overview**.

## 4. Membandingkan Training A dan Training B langsung (±2 menit)
- **Lakukan:** tekan **2**. Tunjuk HUD: Decision Period berubah menjadi 10 dan statistik ter-reset.
> "Ini Model B dari Training B. Bedanya hanya satu parameter: decision period 10, jadi agent hanya mengambil keputusan setiap 10 step, atau 5 kali per detik. Model A 10 kali per detik."
- **Lakukan:** biarkan B beberapa episode, lalu tekan **T** berkali-kali dengan cepat.
> "B juga selalu sampai ke target diam, tetapi geraknya sedikit lebih patah-patah karena koreksi arahnya lebih jarang. Saat target saya pindah-pindah, B lebih lambat bereaksi."
- **Lakukan:** tekan **1** untuk kembali ke Model A, tekan **T** berkali-kali lagi.
> "Bandingkan dengan Model A yang langsung berbelok mengikuti target."
- **Lakukan:** buka `Hasil/ringkasan.md` atau `Hasil/grafik_evaluasi.png` dan `Hasil/grafik_evaluasi_moving.png`.
> "Hasil pengujian otomatis 1000 episode untuk masing-masing model: dengan target diam keduanya sukses 100%, tetapi A sedikit lebih cepat, 50,4 step berbanding 52,9. Saat target berpindah tiap 0,6 detik, A sukses 84,5% sedangkan B 79,9%, dan selisih ini signifikan."
> "Dari sisi training, B butuh 11,5 menit dibanding 7,6 menit untuk A, karena tiap keputusan B mensimulasikan dua kali lebih banyak fisika. Reward akhirnya sama-sama 0,952, tetapi di awal training B lebih sering jatuh, 47% berbanding 27,5%, karena aksi acaknya ditahan lebih lama."
> "Kesimpulannya, decision period yang lebih besar membuat inference lebih hemat, tetapi training lebih lama dan reaksi agent lebih lambat. Untuk tugas ini Model A, decision period 5, adalah yang terbaik."

## 5. Penutup (±15 detik)
- **Lakukan:** **Stop** Play, tampilkan Game view terakhir.
> "Jadi agent berhasil belajar mencapai target secara mandiri dengan PPO. Dari praktikum ini kami belajar bahwa desain observation, action, reward, dan episode sangat menentukan perilaku agent, dan hasil training harus dinilai dari perilakunya langsung, bukan hanya dari angka reward. Terima kasih."

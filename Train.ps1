<#
  GC14 - jalankan training PPO dengan env conda "mlagents" (setup sesuai video ML-Agents Part 1).

  .\Train.ps1 -Run A                          # Training A resmi (A_Baseline): build, 16 area paralel, tanpa grafis
  .\Train.ps1 -Run B                          # Training B resmi (B_DecisionPeriod10)
  .\Train.ps1 -Run A -Watch -RunId A_Video    # demo untuk direkam: build dengan jendela grafis
  .\Train.ps1 -Run A -Editor -RunId A_Editor  # demo di Unity Editor: tunggu "Listening on port 5004", lalu Play
  .\Train.ps1 -TensorBoard                    # grafik reward di http://localhost:6006

  Dengan -RunId, hasil masuk ke results\<RunId> dan TIDAK menimpa run resmi maupun Assets\Models.
#>
param(
    [ValidateSet('A', 'B')][string]$Run = 'A',
    [string]$RunId,
    [switch]$Editor,
    [switch]$Watch,
    [switch]$Resume,
    [switch]$TensorBoard
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$conda = 'D:\miniconda3\Scripts\conda.exe'
Set-Location $root

if ($TensorBoard) {
    & $conda run --no-capture-output -n mlagents tensorboard --logdir "$root\results" --port 6006
    return
}

$official = [string]::IsNullOrWhiteSpace($RunId)
if ($official) { $RunId = @{ A = 'A_Baseline'; B = 'B_DecisionPeriod10' }[$Run] }
$config = "config\MoveToTarget_$Run.yaml"
$mlArgs = @($config, "--run-id=$RunId")

if ($Resume) { $mlArgs += '--resume' } else { $mlArgs += '--force' }

if (-not $Editor) {
    $exe = "$root\Builds\MoveToTarget\MoveToTarget.exe"
    if (-not (Test-Path $exe)) { throw "Build belum ada: $exe (menu GC14 > 2. Build Player)" }
    $mlArgs += "--env=$exe"
    if ($Watch) { $mlArgs += @('--width=1280', '--height=720') }
    else { $mlArgs += '--no-graphics' }
}

New-Item -ItemType Directory -Force "$root\Hasil\logs" | Out-Null
$ErrorActionPreference = 'Continue'  # mlagents menulis warning ke stderr
# Tampilan konsol yang bersih:
#  - sembunyikan peringatan "pkg_resources is deprecated" dari ML-Agents (hanya peringatan, bukan error)
#  - UTF-8 supaya logo Unity tidak jadi karakter acak
#  - stderr dicetak sebagai teks biasa (PowerShell 5.1 menampilkannya merah sebagai NativeCommandError)
$env:PYTHONWARNINGS = 'ignore:pkg_resources is deprecated:UserWarning'
$env:PYTHONIOENCODING = 'utf-8'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Write-Host "mlagents-learn $($mlArgs -join ' ')" -ForegroundColor Cyan
& $conda run --no-capture-output -n mlagents mlagents-learn @mlArgs 2>&1 |
    ForEach-Object { "$_" } |
    Tee-Object -FilePath "$root\Hasil\logs\train_$RunId.log"

$onnx = "$root\results\$RunId\MoveToTarget.onnx"
if ($official -and (Test-Path $onnx)) {
    New-Item -ItemType Directory -Force "$root\Assets\Models" | Out-Null
    Copy-Item $onnx "$root\Assets\Models\MoveToTarget_$Run.onnx" -Force
    Write-Host "Model disalin ke Assets\Models\MoveToTarget_$Run.onnx" -ForegroundColor Green
}

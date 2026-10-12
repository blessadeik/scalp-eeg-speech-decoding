# Launch the KaraOne pre-imagery S17 battery as detached Windows processes.
#
# Each job is created through WMI (Win32_Process.Create), so it is not a child
# of this shell, a terminal window or an editor session, and keeps running if
# any of them closes. Every job pins OMP_NUM_THREADS=4 (PROTOCOL.md operating
# rule 3) and writes its log to results\preimagery_logs\<job>.log.
#
# The S17 script resumes per cell: re-running a job after a restart skips the
# cells already in its --out file and redoes only the cell that was in progress.
#
#   powershell -ExecutionPolicy Bypass -File scripts\run_preimagery_battery.ps1 eegnet_B eegnet_C
#   powershell -ExecutionPolicy Bypass -File scripts\run_preimagery_battery.ps1 eegnet_A bandpower train11_within train11_loso
#   Get-Content results\preimagery_logs\eegnet_B.log -Tail 5      # progress

param([Parameter(Mandatory = $true, ValueFromRemainingArguments = $true)][string[]]$Jobs)

$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv_eeg\Scripts\python.exe"
$logs = Join-Path $root "results\preimagery_logs"
New-Item -ItemType Directory -Force $logs | Out-Null

$s17 = "scripts\s17_spoken_validation.py --source preimagery"
# The same 12 cells that carried 200-draw band-power nulls on 19 August.
$nullCells = "baseline_all68,baseline_scalp,v1_30-45,v1_8-13,v2_emg,v2_nonscalp," +
             "v2_ocular,v2_peripheral,v2_speech_motor,v4_30-45,v4_45-100,v4_8-30"
# The 11-prompt runs behind A2's 61% comparison, with 20260819_080222's config.
$train = "scripts\train.py --cache karaone_preimagery_all_t0.0-2.0_128.0hz_1.0-45.0 " +
         "--model eegnet --F1 16 --D 4 --channels all --epochs 100 --patience 8 " +
         "--no_shuffle_control --notes ""pre-imagery rebuild of 20260819_080222/085742 " +
         "(11 prompts, all 68 channels); windows from the end of rest"""

$defs = @{
    "eegnet_A"       = "$s17 --decoder eegnet --cells baseline_all68,baseline_scalp,v4_8-30,v4_30-45,v4_45-100 --protocols both --out result_logs\s17_preimagery_cells_eegnet_A.json"
    "eegnet_B"       = "$s17 --decoder eegnet --cells v1_1-8,v1_8-13,v1_13-20,v1_20-30,v1_30-45 --protocols both --out result_logs\s17_preimagery_cells_eegnet_B.json"
    "eegnet_C"       = "$s17 --decoder eegnet --cells v2_speech_motor,v2_peripheral,v2_nonscalp,v2_emg,v2_ocular --protocols both --out result_logs\s17_preimagery_cells_eegnet_C.json"
    "bandpower"      = "$s17 --decoder bandpower --cells all --protocols both --null_cells $nullCells --n_shuffle 200 --out result_logs\s17_preimagery_cells_bandpower.json"
    # 2026-10-06: shuffle controls for the EEGNet LOSO cells that survived FDR on
    # the clean data and would otherwise be quoted uncontrolled (PROTOCOL.md
    # invariant 5). 20 draws: at 8-31 min per retraining, 50 did not fit.
    "shuf_mu"        = "$s17 --decoder eegnet --cells v1_8-13 --protocols loso --null_cells v1_8-13 --n_shuffle 20 --out result_logs\s17_preimagery_cells_shuffle_eegnet_mu.json"
    "shuf_motor"     = "$s17 --decoder eegnet --cells v2_speech_motor --protocols loso --null_cells v2_speech_motor --n_shuffle 20 --out result_logs\s17_preimagery_cells_shuffle_eegnet_motor.json"
    "shuf_ocular"    = "$s17 --decoder eegnet --cells v2_ocular --protocols loso --null_cells v2_ocular --n_shuffle 20 --out result_logs\s17_preimagery_cells_shuffle_eegnet_ocular.json"
    # Band-power 200-draw nulls for the 1-8 / 13-20 / 20-30 Hz cells, which had none
    # on 19 August and passed FDR across participants on the clean data.
    "shuf_bp_bands"  = "$s17 --decoder bandpower --cells v1_1-8,v1_13-20,v1_20-30 --protocols both --null_cells v1_1-8,v1_13-20,v1_20-30 --n_shuffle 200 --out result_logs\s17_preimagery_cells_shuffle_bandpower_bands.json"
    "train11_within" = "$train --eval within_subject"
    "train11_loso"   = "$train --eval loso"
}

foreach ($j in $Jobs) {
    if (-not $defs.ContainsKey($j)) { throw "unknown job '$j'; have: $($defs.Keys -join ', ')" }
    $log = Join-Path $logs "$j.log"
    $cmd = "cmd.exe /c ""cd /d ""$root"" && set OMP_NUM_THREADS=4&& set MKL_NUM_THREADS=4&& " +
           "set PYTHONIOENCODING=utf-8&& set PYTHONUNBUFFERED=1&& " +
           """$py"" $($defs[$j]) >> ""$log"" 2>&1"""
    Add-Content -Path $log -Value "=== launched $(Get-Date -Format s): $j" -Encoding utf8
    # Hidden window: on 2026-10-06 three jobs died with "program aborting due to
    # window-CLOSE event" when their visible console windows were closed.
    $startup = New-CimInstance -ClassName Win32_ProcessStartup -ClientOnly -Property @{ ShowWindow = [uint16]0 }
    $r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
        CommandLine = $cmd; ProcessStartupInformation = $startup }
    if ($r.ReturnValue -ne 0) { throw "failed to start $j (WMI return $($r.ReturnValue))" }
    Write-Host "started $j (pid $($r.ProcessId)) -> $log"
}

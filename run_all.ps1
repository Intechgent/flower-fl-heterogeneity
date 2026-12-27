# Runs every poster experiment in a row. Finished runs are skipped, so it can be restarted.
# Usage (repo folder, venv active):  .\run_all.ps1 torso   or   .\run_all.ps1 cifar
param([string]$Which = "torso")

$Rounds  = 30
$Seeds   = 1, 2, 3
$Results = "$HOME\fl-heterogeneity-results"
$Logs    = "$HOME\fl-heterogeneity-logs"
New-Item -ItemType Directory -Force $Logs | Out-Null
$Commit  = git rev-parse --short HEAD
$env:PYTHONUTF8 = "1"            # Flower prints emoji; Windows can't write them to a log without this
$env:PYTHONIOENCODING = "utf-8"

# Each experiment: dataset, partitioner, alpha, number of clients
if ($Which -eq "torso") {
    $Experiments = @(
        @("torso", "natural", "0.1", 10),   # one client per robot recording
        @("torso", "iid",     "0.1", 10),   # same crops shuffled across 10 clients
        @("torso", "iid",     "0.1", 1)     # centralised: one client with all the data
    )
} else {
    $Experiments = @(
        @("cifar10", "iid",       "0.1", 10),
        @("cifar10", "dirichlet", "10",  10),
        @("cifar10", "dirichlet", "0.5", 10),
        @("cifar10", "dirichlet", "0.1", 10)
    )
}

foreach ($seed in $Seeds) {
    foreach ($e in $Experiments) {
        $dataset, $part, $alpha, $n = $e
        $name = "${dataset}_${part}_a${alpha}_e1_lr0.01_n${n}_s${seed}"
        if (Test-Path "$Results\$name.json") { Write-Host "Skip $name (already done)"; continue }
        Write-Host "$(Get-Date -Format HH:mm)  Start $name"
        $cfg = "num-server-rounds=$Rounds dataset='$dataset' partitioner='$part' alpha=$alpha seed=$seed commit='$Commit'"
        flwr run . --stream --federation-config "num-supernodes=$n" --run-config $cfg *> "$Logs\$name.log"
        if (Test-Path "$Results\$name.json") { Write-Host "$(Get-Date -Format HH:mm)  Done  $name" }
        else { Write-Host "FAILED $name, see $Logs\$name.log" }
    }
}
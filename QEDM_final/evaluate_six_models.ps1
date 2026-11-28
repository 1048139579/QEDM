param(
    [ValidateSet('mnist','fashionmnist')][string]$Dataset = 'mnist',
    [string]$NoGateRun = 'mlp_nogate_s42',
    [string]$GateRun = 'mlp_control_s42',
    [string]$EvaluationRun = 'six_models_eval01'
)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    $sampleRoot = "experiments/$Dataset/samples"
    $gateDir = "experiments/$Dataset/$GateRun/generated/samples_classical_mlp_gate_final"
    $noGateDir = "experiments/$Dataset/$NoGateRun/generated/samples_classical_mlp_nogate_final"
    foreach ($model in @('unet','quantum','quantum_nogate','quantum_fixedgate')) {
        if (-not (Test-Path -LiteralPath "$sampleRoot/samples_${model}_final" -PathType Container)) {
            throw "Missing original sample pool: $sampleRoot/samples_${model}_final"
        }
    }
    foreach ($path in @($gateDir, $noGateDir)) {
        if (-not (Test-Path -LiteralPath $path -PathType Container)) { throw "Missing sample pool: $path" }
    }
    $output = "experiments/$Dataset/$EvaluationRun"
    if (Test-Path -LiteralPath $output) { throw "Output already exists; select a new -EvaluationRun: $output" }
    & $python -m tools.eval_ddpm_metrics `
        --config "config/${Dataset}_gate_ablation.yaml" `
        --models unet quantum quantum_nogate quantum_fixedgate classical_mlp_gate classical_mlp_nogate `
        --sample_root $sampleRoot --classical_mlp_gate_dir $gateDir --classical_mlp_nogate_dir $noGateDir `
        --real_count 5000 --fake_count 800 --num_runs 5 --std_ddof 0 --seed 1234 --metric_seed 2020 `
        --output_dir $output
    if ($LASTEXITCODE -ne 0) { throw 'Evaluation failed. See Python error above.' }
    Get-Content -LiteralPath "$output/summary.txt"
} finally {
    Pop-Location
}

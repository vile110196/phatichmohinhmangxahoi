$projectRoot=Split-Path $PSScriptRoot -Parent
$pythonPath=Join-Path $projectRoot '.venv/Scripts/python.exe'
Push-Location $projectRoot
try { & $pythonPath -X utf8 -m assignment.running; $alreadyRunning=($LASTEXITCODE -eq 0) } finally { Pop-Location }
if ($alreadyRunning) { Write-Output 'Pipeline đang chạy; không khởi động trùng.'; return }
$logRoot=Join-Path $projectRoot '.local'
$runProcess=Start-Process -FilePath $pythonPath -ArgumentList @('-X','utf8','-u','-m','assignment.run_all') -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $logRoot 'assignment-pipeline.stdout.log') -RedirectStandardError (Join-Path $logRoot 'assignment-pipeline.stderr.log')
Set-Content -LiteralPath (Join-Path $logRoot 'assignment-pipeline.pid') -Value $runProcess.Id
Write-Output "Sequential assignment pipeline PID $($runProcess.Id)"

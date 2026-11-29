param([string]$pptx,[string]$outDir)
New-Item -ItemType Directory -Force -Path $outDir | Out-Null
$pp = New-Object -ComObject PowerPoint.Application
$pres = $pp.Presentations.Open($pptx, $true, $false, $false)
try { for ($i = 1; $i -le $pres.Slides.Count; $i++) { $pres.Slides.Item($i).Export((Join-Path $outDir ("slide_{0:d2}.png" -f $i)), "PNG", 1920, 1080) }
 Write-Output "Exported $($pres.Slides.Count)" } finally { $pres.Close() }

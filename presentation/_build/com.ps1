param([string]$pptx)
$pp = New-Object -ComObject PowerPoint.Application
$pres = $pp.Presentations.Open($pptx, $true, $false, $false)
foreach($s in $pres.Slides){ foreach($h in $s.Shapes){
 if($h.HasTextFrame -and $h.TextFrame.HasText){ $bh=$h.TextFrame.TextRange.BoundHeight; $bw=$h.TextFrame.TextRange.BoundWidth
  if($bh -gt $h.Height+3 -or ($h.TextFrame.WordWrap -eq 0 -and $h.Left+$bw -gt 955)){ "{0} {1} text {2:n0}x{3:n0} box {4:n0}x{5:n0}" -f $s.SlideIndex,$h.Name,$bw,$bh,$h.Width,$h.Height } }
 if($h.HasTable){ "{0} table bottom {1:n2}in right {2:n2}in" -f $s.SlideIndex,(($h.Top+$h.Height)/72),(($h.Left+$h.Width)/72) } } }
$pres.Close()

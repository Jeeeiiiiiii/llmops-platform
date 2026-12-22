# Builds the pinned corpus snapshot from openFDA drug labels (CC0 1.0, https://open.fda.gov/license).
# Run once with network access. The output, data/snapshot/labels.jsonl, is committed with its SHA-256
# in data/snapshot/SNAPSHOT.json; every later build (including the air-gapped one) uses that file, not the API.
#   ./scripts/get-data.ps1            # writes the snapshot if missing
#   ./scripts/get-data.ps1 -Force     # rebuilds it (a new snapshot means a new index version)
param([int]$Labels = 300, [switch]$Force)
$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 -bor [Net.SecurityProtocolType]::Tls13

$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$outDir = Join-Path $root "data\snapshot"
$out = Join-Path $outDir "labels.jsonl"
if ((Test-Path $out) -and -not $Force) { Write-Output "snapshot exists: $out (use -Force to rebuild)"; exit 0 }
New-Item -ItemType Directory -Force $outDir | Out-Null

# Sections kept from each label. Others (package label text, references, ...) add noise.
$sections = "boxed_warning", "indications_and_usage", "dosage_and_administration", "contraindications",
            "warnings_and_cautions", "warnings", "adverse_reactions", "drug_interactions", "use_in_specific_populations"

$query = 'openfda.product_type:"HUMAN PRESCRIPTION DRUG" AND _exists_:openfda.generic_name AND _exists_:indications_and_usage'
$seen = @{}
$rows = [System.Collections.Generic.List[string]]::new()
$skip = 0
while ($rows.Count -lt $Labels -and $skip -lt 3000) {
    $url = "https://api.fda.gov/drug/label.json?search=$([uri]::EscapeDataString($query))&sort=effective_time:desc&limit=100&skip=$skip"
    $resp = Invoke-RestMethod -Uri $url -UseBasicParsing -TimeoutSec 60
    foreach ($r in $resp.results) {
        $generic = ($r.openfda.generic_name | Select-Object -First 1)
        if (-not $generic) { continue }
        $key = $generic.ToLowerInvariant()
        if ($seen.ContainsKey($key)) { continue }   # many generics share identical label text
        $seen[$key] = $true
        $doc = [ordered]@{
            id = $r.id; set_id = $r.set_id; version = $r.version; effective_time = $r.effective_time
            generic_name = $generic; brand_name = ($r.openfda.brand_name | Select-Object -First 1)
            sections = [ordered]@{}
        }
        foreach ($s in $sections) { if ($r.$s) { $doc.sections[$s] = ($r.$s -join "`n") } }
        $rows.Add(($doc | ConvertTo-Json -Depth 5 -Compress))
        if ($rows.Count -ge $Labels) { break }
    }
    $skip += 100
    Start-Sleep -Milliseconds 400
}

# Sort by set_id so the file (and its hash) doesn't depend on API ordering ties.
$sorted = $rows | Sort-Object { ($_ | ConvertFrom-Json).set_id }
[IO.File]::WriteAllText($out, (($sorted -join "`n") + "`n"), [Text.UTF8Encoding]::new($false))
$sha = (Get-FileHash $out -Algorithm SHA256).Hash.ToLowerInvariant()
$meta = [ordered]@{
    source = "openFDA drug label API (CC0 1.0; GMDN device content excluded, not used here)"
    query = $query; sort = "effective_time:desc"; labels = $sorted.Count
    fetched_utc = (Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ"); sha256 = $sha
}
[IO.File]::WriteAllText((Join-Path $outDir "SNAPSHOT.json"), ($meta | ConvertTo-Json), [Text.UTF8Encoding]::new($false))
Write-Output "wrote $($sorted.Count) labels, sha256 $sha"

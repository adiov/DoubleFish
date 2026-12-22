#Requires -Version 7.4
[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [string] $Toolchain,
    [Parameter(Mandatory)]
    [string] $Target,
    [Parameter(Mandatory)]
    [string] $OutputPath
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$tree = cargo "+$Toolchain" tree --locked --target $Target --edges normal --prefix none -p doublefish-app -p doublefish-cli -p doublefish-ofx --format '{p}'
$selected = @{}
foreach ($line in $tree) {
    if ($line -match '^(\S+) v(\S+)') {
        $selected["$($Matches[1]) $($Matches[2])"] = $true
    }
}

$metadata = cargo "+$Toolchain" metadata --locked --format-version 1 --filter-platform $Target | ConvertFrom-Json
$licenseName = '^(LICEN[CS]E|COPYING|NOTICE|AUTHORS|COPYRIGHT|UNLICENSE)(?:[._-].*)?$'
$upstreamCache = @{}

# Crates that omit their workspace licence still record their upstream revision.
# The matching public release tag also covers revisions rebased before tagging.
function Get-UpstreamNotices($package, $folder) {
    $vcs = Get-Content -Raw -LiteralPath (Join-Path $folder '.cargo_vcs_info.json') | ConvertFrom-Json
    $revision = $vcs.git.sha1
    if ($revision -notmatch '^[0-9a-f]{40}$' -or $package.repository -notmatch '^https?://github\.com/([a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+)(?:/|$)') {
        throw "Cannot locate an exact upstream licence for $($package.name)."
    }
    $slug = $Matches[1] -replace '\.git$', ''
    $key = "$slug/$revision/$($package.version)"
    if (!$upstreamCache.ContainsKey($key)) {
        $notices = @()
        $names = @('LICENSE', 'LICENSE.txt', 'LICENSE.md', 'COPYING', 'NOTICE')
        foreach ($kind in @('MIT', 'APACHE', 'ZLIB')) {
            $names += "LICENSE-$kind", "LICENSE-$kind.txt"
        }
        foreach ($ref in @($revision, $package.version, "v$($package.version)", "$($package.name)-$($package.version)")) {
            foreach ($name in $names) {
                $uri = "https://raw.githubusercontent.com/$slug/$ref/$name"
                $response = Invoke-WebRequest -Uri $uri -SkipHttpErrorCheck -TimeoutSec 30
                if ($response.StatusCode -eq 404) { continue }
                if ($response.StatusCode -ne 200) { throw "Could not retrieve $uri (HTTP $($response.StatusCode))." }
                $notices += [PSCustomObject]@{ Name = "$name ($uri)"; Text = $response.Content }
            }
            if ($notices.Count) { break }
        }
        # dispatch 0.2.0 declares MIT in Cargo.toml and has no separate licence file at its published revision.
        if (!$notices.Count -and $package.name -eq 'dispatch' -and $package.version -eq '0.2.0' -and $package.license -eq 'MIT') {
            $uri = 'https://spdx.org/licenses/MIT.txt'
            $mit = (Invoke-WebRequest -Uri $uri -TimeoutSec 30).Content
            $authors = $package.authors -join ', '
            $text = "Cargo authors: $authors" + [Environment]::NewLine + $mit
            $notices += [PSCustomObject]@{ Name = "MIT licence declared in Cargo.toml ($uri)"; Text = $text }
        }
        if (!$notices.Count) { throw "No upstream licence found for $($package.name) at $key." }
        $upstreamCache[$key] = $notices
    }
    $upstreamCache[$key]
}

$writer = [IO.StreamWriter]::new($OutputPath, $false, [Text.UTF8Encoding]::new($false))
try {
    $writer.WriteLine("Cargo dependencies for DoubleFish ($Target)")
    $packages = $metadata.packages | Where-Object { $_.source -and $selected.ContainsKey("$($_.name) $($_.version)") } |
        Sort-Object name, version
    foreach ($package in $packages) {
        $folder = Split-Path -Parent $package.manifest_path
        $paths = @(Get-ChildItem -LiteralPath $folder -File | Where-Object Name -Match $licenseName)
        if ($package.license_file) {
            $paths += Get-Item -LiteralPath (Join-Path $folder $package.license_file)
        }
        if ($paths) {
            $notices = foreach ($path in ($paths | Sort-Object FullName -Unique)) {
                [PSCustomObject]@{ Name = $path.Name; Text = (Get-Content -Raw -LiteralPath $path.FullName) }
            }
        } else {
            $notices = Get-UpstreamNotices $package $folder
        }

        $writer.WriteLine()
        $writer.WriteLine("$($package.name) $($package.version) | $($package.license)")
        $writer.WriteLine($package.repository)
        foreach ($notice in $notices) {
            $writer.WriteLine()
            $writer.WriteLine($notice.Name)
            $writer.WriteLine($notice.Text)
        }
    }
} finally {
    $writer.Dispose()
}

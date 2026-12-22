#Requires -Version 7.4
[CmdletBinding()]
param([string] $OutputPath)

$ErrorActionPreference = 'Stop'
$repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
if (!$OutputPath) { $OutputPath = Join-Path $repo 'dist/DoubleFish-source.zip' }
$output = [IO.Path]::GetFullPath($OutputPath, (Get-Location).ProviderPath)

# Only build inputs, public documentation and redistribution notices belong in the download.
$files = @(
    'Cargo.toml', 'Cargo.lock', 'README.md', 'LICENSE', 'THIRD-PARTY.md',
    '.cargo/config.toml', '.github/workflows/release.yml', '.gitattributes', '.gitignore',
    'docs/guide.md', 'docs/media/canon-sample.gif', 'docs/media/doublefish.png',
    'docs/media/comfort-check.png', 'docs/media/headset-preview.png',
    'docs/media/preview-and-trim.png', 'docs/media/preview-colour.png',
    'docs/media/stereo-alignment.png', 'docs/media/vr180-export.png',
    'crates/doublefish-crx/README.md', 'crates/doublefish-crx/LICENSE.LGPL-2.1.txt',
    'crates/doublefish-core/assets/ArtCNN_C4F16.glsl', 'crates/doublefish-core/assets/colour-model.bin',
    'crates/doublefish-core/assets/LICENSE.ArtCNN.txt', 'crates/doublefish-core/assets/LICENSE.NvidiaNvdecode.txt',
    'crates/doublefish-cli/src/tests/dotnet_values.txt',
    'licenses/OpenFX.txt',
    'licenses/fonts/emoji-icon-font-mit-license.txt', 'licenses/fonts/Hack-Regular.txt',
    'licenses/fonts/OFL.txt', 'licenses/fonts/UFL.txt',
    'tools/release/Build-DoubleFish.ps1', 'tools/release/BuildPaths.ps1',
    'tools/release/Package-DoubleFish.ps1', 'tools/release/Package-DoubleFishSource.ps1',
    'tools/release/Write-DependencyNotices.ps1'
)
$files += Get-ChildItem (Join-Path $repo 'crates') -Recurse -File | ForEach-Object {
    $name = [IO.Path]::GetRelativePath($repo, $_.FullName).Replace('\', '/')
    if ($name -cmatch '^crates/[^/]+/(Cargo\.toml|build\.rs|(src|tests|examples|benches)/.+\.(rs|html|wgsl|cu|ptx))$') { $name }
}
$directory = [IO.Path]::GetDirectoryName($output)
[IO.Directory]::CreateDirectory($directory) | Out-Null
$temporary = Join-Path $directory ([guid]::NewGuid().ToString() + '.zip')
$privateText = @(
    '(?i)(?:[a-z]:[\\/]+(?:users|documents and settings)[\\/]+|/(?:users|home)/)[\p{L}\d._-]+[\\/]+',
    '(?i)\b[A-Z]\d{3}C\d{3}_[A-Z\d_ -]+\.(?:crm|mov|mp4)\b',
    '(?i)\bMVI_\d{4,}\.(?:mov|mp4)\b',
    '(?i)\b[A-Z\d_]{4}\d{4,}\.(?:jpe?g|cr[23])\b',
    '-----BEGIN (?:OPENSSH |RSA |EC |DSA |ENCRYPTED )?PRIVATE KEY-----'
) -join '|'
try {
    $archive = [IO.Compression.ZipFile]::Open($temporary, 'Create')
    try {
        $checkedDirectories = [Collections.Generic.HashSet[string]]::new()
        foreach ($name in ($files | Sort-Object -Unique)) {
            $item = Get-Item -Force -LiteralPath (Join-Path $repo $name)
            if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Unexpected source link: $name" }
            $parent = $item.Directory
            while ($parent.FullName -ne $repo -and $checkedDirectories.Add($parent.FullName)) {
                if ($parent.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Unexpected linked source directory: $name" }
                $parent = $parent.Parent
            }
            if ($item.Extension -notin @('.bin', '.gif', '.png') -and [IO.File]::ReadAllText($item.FullName) -match $privateText) {
                throw "Private path, recording name, or key material in source archive input: $name"
            }
            [IO.Compression.ZipFileExtensions]::CreateEntryFromFile($archive, $item.FullName, "DoubleFish/$name", 'Optimal') | Out-Null
        }
    } finally { $archive.Dispose() }
    [IO.File]::Move($temporary, $output, $true)
} finally {
    if ([IO.File]::Exists($temporary)) { [IO.File]::Delete($temporary) }
}

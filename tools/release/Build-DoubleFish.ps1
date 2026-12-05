#Requires -Version 7.4
[CmdletBinding()]
param([string] $Toolchain, [string] $Target)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
. "$PSScriptRoot/BuildPaths.ps1"
$repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$cargoToolchain = @(if ($Toolchain) { "+$Toolchain" })
$cargoTarget = @(if ($Target) { '--target'; $Target })
$previousFlags = $env:CARGO_ENCODED_RUSTFLAGS
Push-Location -LiteralPath $repo
try {
    $buildTarget = $Target
    if (!$buildTarget) {
        $hostLine = rustc @cargoToolchain -vV | Select-String '^host: (\S+)$'
        $buildTarget = $hostLine.Matches[0].Groups[1].Value
    }
    $metadata = cargo @cargoToolchain metadata --locked --format-version 1 --filter-platform $buildTarget | ConvertFrom-Json
    Initialize-DoubleFishBuildPaths $repo $metadata
    $binaries = @{}
    cargo @cargoToolchain build --release --locked @cargoTarget -p doublefish-app -p doublefish-cli --message-format=json-render-diagnostics |
        ForEach-Object {
            $artifact = ConvertFrom-Json $_
            if ($artifact.reason -eq 'compiler-artifact' -and $artifact.executable -and $artifact.target.name -in @('doublefish-app','doublefish')) {
                $binaries[$artifact.target.name] = $artifact.executable
            }
        }
    if ($binaries.Count -ne 2) { throw 'Cargo did not report both release executables.' }
    Assert-DoubleFishBuildPathsRemoved @($binaries.Values) $repo $metadata
} finally {
    $env:CARGO_ENCODED_RUSTFLAGS = $previousFlags
    Pop-Location
}

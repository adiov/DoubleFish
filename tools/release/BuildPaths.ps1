# Local path mappings for the stable Rust compiler. The generated Cargo config belongs
# beside build artifacts; it contains the actual paths on the machine doing the build.
function Get-DoubleFishBuildPaths([string] $Repo, $Metadata) {
    $profileDir = [Environment]::GetFolderPath('UserProfile')
    $cargoDir = if ($env:CARGO_HOME) { $env:CARGO_HOME } else { Join-Path $profileDir '.cargo' }
    $rustupDir = if ($env:RUSTUP_HOME) { $env:RUSTUP_HOME } else { Join-Path $profileDir '.rustup' }
    $paths = [ordered]@{}
    $paths[$profileDir] = '/build/user-dir'
    $paths[[IO.Path]::GetTempPath()] = '/build/temp'
    $paths[$rustupDir] = '/rustup'
    $cargoDir = [IO.Path]::GetFullPath($cargoDir, $Repo)
    $paths[$cargoDir] = '/cargo'
    $paths[$Repo] = '/src/doublefish'
    $paths[$Metadata.target_directory] = '/build/target'
    $paths[$Metadata.build_directory] = '/build/target'
    # Vendored registries and path dependencies can also live outside the repository and cache.
    foreach ($package in $Metadata.packages) {
        $directory = [IO.Path]::GetDirectoryName($package.manifest_path)
        $insideKnownRoot = $false
        foreach ($root in @($Repo, $cargoDir)) {
            $relative = [IO.Path]::GetRelativePath($root, $directory)
            if (![IO.Path]::IsPathRooted($relative) -and $relative -ne '..' -and !$relative.StartsWith('..' + [IO.Path]::DirectorySeparatorChar)) {
                $insideKnownRoot = $true
                break
            }
        }
        if (!$insideKnownRoot) { $paths[$directory] = "/cargo/deps/$($package.name)-$($package.version)" }
    }
    $mappings = foreach ($path in $paths.Keys) {
        $full = [IO.Path]::TrimEndingDirectorySeparator([IO.Path]::GetFullPath($path, $Repo))
        foreach ($form in @($full, $full.Replace('\','/')) | Select-Object -Unique) {
            [pscustomobject]@{ From = $form; To = $paths[$path] }
        }
    }
    # rustc applies the last matching prefix. Prefer specific roots over the home directory.
    $mappings | Sort-Object { $_.From.Length }, From
}

function Initialize-DoubleFishBuildPaths([string] $Repo, $Metadata) {
    $flags = @(Get-DoubleFishBuildPaths $Repo $Metadata | ForEach-Object { "--remap-path-prefix=$($_.From)=$($_.To)" })
    $flags += '--remap-path-scope=object'
    $toml = "[target.'cfg(all())']`nrustflags = " + (ConvertTo-Json -InputObject $flags -Compress) + "`n"
    $dir = [IO.Directory]::CreateDirectory((Join-Path $Repo 'target'))
    $config = Join-Path $dir.FullName 'build-paths.toml'
    if (!(Test-Path -LiteralPath $config) -or [IO.File]::ReadAllText($config) -cne $toml) {
        $tempConfig = Join-Path $dir.FullName ("build-paths-{0}.tmp" -f [guid]::NewGuid())
        try {
            [IO.File]::WriteAllText($tempConfig, $toml)
            [IO.File]::Move($tempConfig, $config, $true)
        } finally {
            [IO.File]::Delete($tempConfig)
        }
    }
    # Explicit environment flags have higher priority than Cargo configuration.
    if ($env:CARGO_ENCODED_RUSTFLAGS -or $env:RUSTFLAGS) {
        $separator = [char]31
        $existing = if ($env:CARGO_ENCODED_RUSTFLAGS) { $env:CARGO_ENCODED_RUSTFLAGS.Split($separator) }
                    else { $env:RUSTFLAGS.Split(' ', [StringSplitOptions]::RemoveEmptyEntries) }
        $env:CARGO_ENCODED_RUSTFLAGS = (@($existing) + @($flags | Where-Object { $_ -cnotin $existing })) -join $separator
    }
}

function Assert-DoubleFishBuildPathsRemoved([string[]] $Binaries, [string] $Repo, $Metadata) {
    $mappings = @(Get-DoubleFishBuildPaths $Repo $Metadata)
    foreach ($binary in $Binaries) {
        $bytes = [IO.File]::ReadAllBytes($binary)
        if ($bytes.Length -eq 0) { throw "Empty executable: $([IO.Path]::GetFileName($binary))." }
        $utf8 = [Text.Encoding]::UTF8.GetString($bytes)
        # A Windows wide string may begin at either byte alignment.
        $wide = [Text.Encoding]::Unicode.GetString($bytes)
        $odd = [Text.Encoding]::Unicode.GetString($bytes, 1, $bytes.Length - 1)
        $homePattern = '(?i)(?:[a-z]:[\\/](?:users|documents and settings)[\\/]|/users/|/home/)[^/\\\x00-\x1f]{1,128}[\\/]'
        if ($utf8 -match $homePattern -or $wide -match $homePattern -or $odd -match $homePattern) {
            throw "A user's home path remains in $([IO.Path]::GetFileName($binary))."
        }
        foreach ($mapping in $mappings) {
            # Shared system temporary directories are also legitimate runtime defaults.
            if ($mapping.From -in @('/tmp','/private/tmp','/var/tmp','/private/var/tmp') -or
                $mapping.From -eq [IO.Path]::GetPathRoot($mapping.From)) { continue }
            if ($utf8.Contains($mapping.From, [StringComparison]::OrdinalIgnoreCase) -or
                $wide.Contains($mapping.From, [StringComparison]::OrdinalIgnoreCase) -or
                $odd.Contains($mapping.From, [StringComparison]::OrdinalIgnoreCase)) {
                throw "A local build path remains in $([IO.Path]::GetFileName($binary))."
            }
        }
    }
}

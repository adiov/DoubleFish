#Requires -Version 7.4
[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [string] $Toolchain,
    [Parameter(Mandatory)]
    [ValidateSet('x86_64-pc-windows-gnullvm', 'aarch64-apple-darwin')]
    [string] $Target,
    [string] $OutputDirectory
)

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
. "$PSScriptRoot/BuildPaths.ps1"
$repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$dist = if ($OutputDirectory) {
    [IO.Path]::GetFullPath($OutputDirectory, (Get-Location).ProviderPath)
} else {
    Join-Path $repo 'dist'
}
$platform = if ($Target -eq 'x86_64-pc-windows-gnullvm') { 'windows-x64' } else { 'macos-arm64' }
if (($platform -eq 'windows-x64' -and !$IsWindows) -or ($platform -eq 'macos-arm64' -and !$IsMacOS)) {
    throw "Run the packager on $platform so it can test the packaged binaries."
}

function Copy-PackageNotice([string] $SourceRoot, [string] $DestinationRoot, [string] $RelativePath) {
    $item = Get-Item -LiteralPath (Join-Path $SourceRoot $RelativePath)
    if ($item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Expected a regular notice file at $RelativePath."
    }
    for ($parent = $item.Directory; $parent -and $parent.FullName -ne $SourceRoot; $parent = $parent.Parent) {
        if ($parent.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Unexpected link in notice path: $RelativePath" }
    }
    $destination = Join-Path $DestinationRoot $RelativePath
    New-Item -ItemType Directory -Path (Split-Path -Parent $destination) -Force | Out-Null
    Copy-Item -LiteralPath $item.FullName -Destination $destination
}

Push-Location -LiteralPath $repo
try {
    & "$PSScriptRoot/Build-DoubleFish.ps1" -Toolchain $Toolchain -Target $Target
    $metadata = cargo "+$Toolchain" metadata --locked --no-deps --format-version 1 | ConvertFrom-Json
    if ($LASTEXITCODE -ne 0) { throw 'Could not read Cargo metadata.' }
    $version = ($metadata.packages | Where-Object name -eq 'doublefish-app').version
    $binaries = Join-Path $metadata.target_directory "$Target/release"
    $work = Join-Path $metadata.target_directory ('package-' + [guid]::NewGuid().ToString('N'))
    $package = Join-Path $work 'DoubleFish'
    $licenses = Join-Path $package 'licenses'
    New-Item -ItemType Directory -Path $licenses, $dist -Force | Out-Null

    $notices = @(
        'LICENSE',
        'THIRD-PARTY.md',
        'crates/doublefish-crx/README.md',
        'crates/doublefish-crx/LICENSE.LGPL-2.1.txt',
        'crates/doublefish-core/assets/LICENSE.ArtCNN.txt',
        'crates/doublefish-core/assets/LICENSE.NvidiaNvdecode.txt',
        'licenses/OpenFX.txt',
        'licenses/fonts/emoji-icon-font-mit-license.txt',
        'licenses/fonts/Hack-Regular.txt',
        'licenses/fonts/OFL.txt',
        'licenses/fonts/UFL.txt'
    )
    foreach ($notice in $notices) {
        Copy-PackageNotice $repo $package $notice
    }
    $sysroot = rustc "+$Toolchain" --print sysroot
    $rustDoc = Join-Path $sysroot 'share/doc/rust'
    $rustNotices = Join-Path $licenses 'Rust'
    Copy-PackageNotice $rustDoc $rustNotices 'COPYRIGHT-library.html'
    $compilerHost = (rustc "+$Toolchain" -vV | Select-String '^host: (\S+)$').Matches[0].Groups[1].Value
    $manifest = Join-Path $sysroot "lib/rustlib/manifest-rustc-$compilerHost"
    $rustLicenses = @(foreach ($entry in Get-Content -LiteralPath $manifest) {
        if ($entry.StartsWith('file:share/doc/rust/licenses/')) {
            $relative = $entry.Substring('file:share/doc/rust/'.Length)
            if ($relative -cnotmatch '^licenses/(?:[A-Za-z0-9][A-Za-z0-9._+-]*/)*[A-Za-z0-9][A-Za-z0-9._+-]*$') {
                throw 'Unexpected Rust license path in the toolchain manifest.'
            }
            $relative
        }
    })
    if (!$rustLicenses.Count) { throw 'No Rust licenses were listed in the toolchain manifest.' }
    foreach ($notice in $rustLicenses) { Copy-PackageNotice $rustDoc $rustNotices $notice }
    & "$PSScriptRoot/Write-DependencyNotices.ps1" -Toolchain $Toolchain -Target $Target -OutputPath (Join-Path $licenses 'Cargo-dependencies.txt')

    # Assemble the plugin before signing the enclosing application. The archive
    # includes only the platform-specific executable directory for this build.
    if ($IsWindows) {
        $pluginBundlePath = 'DoubleFish.ofx.bundle'
        $pluginExecutablePath = 'Contents/Win64/DoubleFish.ofx'
        $library = 'doublefish_ofx.dll'
    } else {
        $pluginBundlePath = 'DoubleFish.app/Contents/Resources/DoubleFish.ofx.bundle'
        $pluginExecutablePath = 'Contents/MacOS/DoubleFish.ofx'
        $library = 'libdoublefish_ofx.dylib'
    }
    $pluginBundle = Join-Path $package $pluginBundlePath
    $plugin = Join-Path $pluginBundle $pluginExecutablePath
    $pluginResources = Join-Path $pluginBundle 'Contents/Resources'
    New-Item -ItemType Directory -Path (Split-Path -Parent $plugin), $pluginResources -Force | Out-Null
    Copy-Item -LiteralPath (Join-Path $binaries $library) -Destination $plugin
    Set-Content -LiteralPath (Join-Path $pluginResources 'version.txt') -Value $version -Encoding utf8NoBOM -NoNewline
    if ($IsMacOS) {
        @"
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleIdentifier</key><string>org.doublefish.ofx</string>
    <key>CFBundleName</key><string>DoubleFish</string>
    <key>CFBundleExecutable</key><string>DoubleFish.ofx</string>
    <key>CFBundlePackageType</key><string>BNDL</string>
    <key>CFBundleShortVersionString</key><string>$version</string>
    <key>CFBundleVersion</key><string>$version</string>
</dict>
</plist>
"@ | Set-Content -LiteralPath (Join-Path $pluginBundle 'Contents/Info.plist') -Encoding utf8NoBOM
        chmod +x $plugin
        codesign --force --sign - $plugin
        codesign --force --sign - $pluginBundle
    }

    if ($IsWindows) {
        Copy-Item -LiteralPath (Join-Path $binaries 'doublefish-app.exe'), (Join-Path $binaries 'doublefish.exe') -Destination $package
        $appPath = 'doublefish-app.exe'
        $cliPath = 'doublefish.exe'
    } else {
        $bundle = Join-Path $package 'DoubleFish.app'
        $contents = Join-Path $bundle 'Contents'
        $macos = Join-Path $contents 'MacOS'
        $resources = Join-Path $contents 'Resources'
        $iconset = Join-Path $work 'DoubleFish.iconset'
        $appPath = 'DoubleFish.app/Contents/MacOS/doublefish-app'
        $cliPath = 'doublefish'
        New-Item -ItemType Directory -Path $macos, $resources, $iconset -Force | Out-Null
        Copy-Item -LiteralPath (Join-Path $binaries 'doublefish-app') -Destination $macos
        Copy-Item -LiteralPath (Join-Path $binaries 'doublefish') -Destination $package
        foreach ($size in @(16, 32, 128, 256, 512)) {
            sips -z $size $size docs/media/doublefish.png --out (Join-Path $iconset "icon_${size}x${size}.png") | Out-Null
            $retina = $size * 2
            sips -z $retina $retina docs/media/doublefish.png --out (Join-Path $iconset "icon_${size}x${size}@2x.png") | Out-Null
        }
        iconutil -c icns $iconset -o (Join-Path $resources 'DoubleFish.icns')
        @"
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleIdentifier</key><string>org.doublefish.app</string>
    <key>CFBundleName</key><string>DoubleFish</string>
    <key>CFBundleExecutable</key><string>doublefish-app</string>
    <key>CFBundleIconFile</key><string>DoubleFish.icns</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleShortVersionString</key><string>$version</string>
    <key>CFBundleVersion</key><string>$version</string>
</dict>
</plist>
"@ | Set-Content -LiteralPath (Join-Path $contents 'Info.plist') -Encoding utf8NoBOM
        $app = Join-Path $package $appPath
        $cli = Join-Path $package $cliPath
        chmod +x $app $cli
        codesign --force --sign - $bundle
        codesign --force --sign - $cli
    }

    $filename = "DoubleFish-$platform.zip"
    $archive = Join-Path $work $filename
    $extracted = Join-Path $work 'extracted'
    if ($IsWindows) {
        Compress-Archive -LiteralPath $package -DestinationPath $archive -Force
        Expand-Archive -LiteralPath $archive -DestinationPath $extracted
    } else {
        ditto -c -k --keepParent $package $archive
        ditto -x -k $archive $extracted
    }

    # Exercise the extracted binaries with a generated clip and installed FFmpeg.
    $package = Join-Path $extracted 'DoubleFish'
    $app = Join-Path $package $appPath
    $cli = Join-Path $package $cliPath
    $pluginBundle = Join-Path $package $pluginBundlePath
    $plugin = Join-Path $pluginBundle $pluginExecutablePath
    $installedVersion = Get-Content -Raw -LiteralPath (Join-Path $pluginBundle 'Contents/Resources/version.txt')
    if ($installedVersion -cne $version) { throw 'The packaged OpenFX version does not match the app.' }
    Assert-DoubleFishBuildPathsRemoved @($app,$cli,$plugin) $repo $metadata
    if ($IsMacOS) {
        codesign --verify --strict $pluginBundle
        codesign --verify --strict (Join-Path $package 'DoubleFish.app')
        codesign --verify --strict $cli
    }
    cargo "+$Toolchain" run --locked --release --target $Target -p doublefish-ofx --example smoke -- $plugin | Out-Host
    if ($LASTEXITCODE -ne 0) { throw 'The packaged OpenFX smoke test failed.' }
    $clip = Join-Path $work 'test.mp4'
    $smoke = Join-Path $work 'smoke'
    ffmpeg -hide_banner -loglevel error -f lavfi -i 'testsrc2=size=640x320:rate=30' -t 1 -c:v libx264 -pix_fmt yuv420p $clip
    & $app --smoke $clip $smoke | Out-Host
    if ($LASTEXITCODE -ne 0) { throw 'The packaged desktop smoke test failed.' }
    $output = Join-Path $smoke 'smoke_export.mp4'
    ffprobe -v error -show_entries stream=codec_name -of csv=p=0 $output
    & $cli inspect $output
    if ($LASTEXITCODE -ne 0) { throw 'The packaged CLI could not inspect the export.' }

    $hash = (Get-FileHash -LiteralPath $archive).Hash.ToLowerInvariant()
    Set-Content -LiteralPath "$archive.sha256" -Value "$hash  $filename" -Encoding utf8NoBOM
    Copy-Item -LiteralPath $archive, "$archive.sha256" -Destination $dist -Force
    Write-Output (Join-Path $dist $filename)
} finally {
    Pop-Location
}

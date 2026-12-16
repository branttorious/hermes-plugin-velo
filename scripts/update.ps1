<#
.SYNOPSIS
Safely update a git-installed tach plugin in place on Windows.

.DESCRIPTION
Fast-forwards the plugin repository without touching user configuration
($env:HERMES_HOME\config.yaml) or JSONL metrics logs ($env:HERMES_HOME\plugin-data\tach\).
#>

$ErrorActionPreference = "Stop"

$PluginDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$HermesHome = if ($env:HERMES_HOME) { $env:HERMES_HOME } else { Join-Path $HOME ".hermes" }

if (-not (Test-Path (Join-Path $PluginDir ".git"))) {
    Write-Error "Error: $PluginDir is not a git checkout. Use 'hermes plugins update tach' or 'pip install --upgrade hermes-plugin-tach'."
    exit 1
}

$Dirty = git -C $PluginDir status --porcelain
if ($Dirty) {
    Write-Error "Error: local uncommitted changes detected in $PluginDir. Commit or stash them before updating."
    exit 1
}

function Get-PluginVersion {
    $line = Select-String -Path (Join-Path $PluginDir "plugin.yaml") -Pattern '^version:\s*"?([^"\r\n]+)"?' | Select-Object -First 1
    if ($line) { return $line.Matches[0].Groups[1].Value.Trim() }
    return "unknown"
}

$OldVersion = Get-PluginVersion
Write-Host "Updating tach in $PluginDir (current: v$OldVersion)..."

git -C $PluginDir fetch --tags --prune
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

git -C $PluginDir pull --ff-only
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$NewVersion = Get-PluginVersion
Write-Host "Updated tach: v$OldVersion -> v$NewVersion"
Write-Host "External config ($HermesHome\config.yaml) and data ($HermesHome\plugin-data\tach\) were preserved."
Write-Host "Restart Hermes Agent to load the updated plugin."

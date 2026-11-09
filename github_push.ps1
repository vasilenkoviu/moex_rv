param(
    [string]$RepoName = 'rv-moex',
    [ValidateSet('private', 'public')]
    [string]$Visibility = 'private',
    [string]$RemoteUrl = ''
)
$ErrorActionPreference = 'Stop'

function Invoke-Checked {
    param([string]$Exe, [string[]]$CmdArgs)
    & $Exe @CmdArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Команда завершилась с ошибкой: $Exe $($CmdArgs -join ' ')"
    }
}

if ($RemoteUrl) {
    $existing = git remote
    if ($existing -contains 'origin') {
        Invoke-Checked git @('remote', 'set-url', 'origin', $RemoteUrl)
    } else {
        Invoke-Checked git @('remote', 'add', 'origin', $RemoteUrl)
    }
    Invoke-Checked git @('push', '-u', 'origin', 'main')
}
elseif (Get-Command gh -ErrorAction SilentlyContinue) {
    Invoke-Checked gh @('repo', 'create', $RepoName, "--$Visibility", '--source=.', '--remote=origin', '--push')
}
else {
    Write-Host 'GitHub CLI (gh) не найден.'
    Write-Host '1) Создайте пустой репозиторий на github.com (без README и .gitignore).'
    Write-Host '2) Выполните: .\github_push.ps1 -RemoteUrl https://github.com/<логин>/<репозиторий>.git'
}

<#
.SYNOPSIS
  Checks a running Windows OCR-MCP / OvisOCR3 stack over loopback.
.DESCRIPTION
  1. Initializes a Streamable HTTP MCP client and lists the relevant tools.
  2. Calls get_status(check_upstream=true) to verify the configured model.
  3. Calls process_document on one image or one PDF page. For a PDF it forces
     OCR (not embedded text extraction). It sends a path, not a file upload.
  Start the services before running this script. No files are modified.
.PARAMETER SourcePath
  Server-local image/PDF path. Relative paths are relative to OCR_DOCUMENT_ROOT,
  not your current directory. Default: ovisocr3-smoke.png in that root.
.PARAMETER ExpectedText
  Optional known text. Comparison is case-insensitive and collapses whitespace.
.PARAMETER ShowText
  Print recognized text. It is not shown by default.
.EXAMPLE
  .\Test-OcrMcp.ps1 -SourcePath 'sample.pdf' -Page 1 -ExpectedText 'Invoice'
.EXAMPLE
  .\Test-OcrMcp.ps1 -SourcePath 'D:\OCR\documents\scan.png' -ShowText
.NOTES
  Designed for Windows PowerShell 5.1 and PowerShell 7. No extra modules.
  Exit codes: 0 success; 1 MCP handshake; 2 upstream; 3 OCR.
#>
[CmdletBinding()]
param(
    [ValidateNotNullOrEmpty()][string] $SourcePath = 'ovisocr3-smoke.png',
    [ValidateRange(1, 65535)][int] $McpPort = 10859,
    [ValidateRange(1, 2147483647)][int] $Page = 1,
    [ValidateRange(150, 300)][int] $Dpi = 200,
    [ValidateRange(1, 600)][int] $CheckTimeoutSec = 20,
    [ValidateRange(1, 3600)][int] $OcrTimeoutSec = 240,
    [string] $ExpectedText,
    [switch] $ShowText
)

$ErrorActionPreference = 'Stop'
$endpoint = "http://127.0.0.1:$McpPort/mcp"
$state = @{ Id = 0; Session = ''; Version = '' }
$client = $null
$handler = $null
$stage = 1
$exitCode = 0
$recognized = $null

function Send-Mcp {
    param(
        [Parameter(Mandatory)][string] $Method,
        [hashtable] $Params = @{},
        [int] $TimeoutSec = $CheckTimeoutSec,
        [switch] $Notification
    )
    $payload = @{ jsonrpc = '2.0'; method = $Method }
    if ($Params.Count -gt 0) { $payload.params = $Params }
    if (-not $Notification) {
        $state.Id++
        $payload.id = $state.Id
    }

    $req = [System.Net.Http.HttpRequestMessage]::new([System.Net.Http.HttpMethod]::Post, $endpoint)
    $cancel = [System.Threading.CancellationTokenSource]::new()
    $response = $null
    $timer = [Diagnostics.Stopwatch]::StartNew()
    $reader = $null
    try {
        $req.Headers.Add('Accept', 'application/json, text/event-stream')
        if ($state.Session) { $req.Headers.Add('Mcp-Session-Id', $state.Session) }
        if ($state.Version) { $req.Headers.Add('MCP-Protocol-Version', $state.Version) }
        $json = ConvertTo-Json -InputObject $payload -Depth 12 -Compress
        $req.Content = [System.Net.Http.StringContent]::new($json, [Text.Encoding]::UTF8, 'application/json')
        $cancel.CancelAfter([TimeSpan]::FromSeconds($TimeoutSec))
        $response = $client.SendAsync($req, [System.Net.Http.HttpCompletionOption]::ResponseHeadersRead, $cancel.Token).GetAwaiter().GetResult()
        if (-not $response.IsSuccessStatusCode) {
            throw ('{0}: HTTP {1} {2} at {3}' -f $Method, [int]$response.StatusCode, $response.ReasonPhrase, $endpoint)
        }
        if ($Method -eq 'initialize' -and $response.Headers.Contains('Mcp-Session-Id')) {
            $state.Session = @($response.Headers.GetValues('Mcp-Session-Id'))[0]
        }
        if ($Notification) { return }
        $type = $response.Content.Headers.ContentType.MediaType
        if ($type -eq 'application/json') {
            $pending = $response.Content.ReadAsStringAsync()
            if (-not $pending.Wait([int][math]::Max(1, $TimeoutSec * 1000 - $timer.ElapsedMilliseconds))) {
                throw "Response body timed out for $Method"
            }
            $rpc = ConvertFrom-Json -InputObject ($pending.GetAwaiter().GetResult())
        } elseif ($type -eq 'text/event-stream') {
            $pending = $response.Content.ReadAsStreamAsync()
            if (-not $pending.Wait([int][math]::Max(1, $TimeoutSec * 1000 - $timer.ElapsedMilliseconds))) {
                throw "Response stream timed out for $Method"
            }
            $reader = [IO.StreamReader]::new($pending.GetAwaiter().GetResult(), [Text.Encoding]::UTF8)
            $data = [System.Collections.Generic.List[string]]::new()
            $rpc = $null
            while ($true) {
                $pending = $reader.ReadLineAsync()
                $remaining = $TimeoutSec * 1000 - $timer.ElapsedMilliseconds
                if ($remaining -le 0 -or -not $pending.Wait([int]$remaining)) {
                    throw "SSE response timed out for $Method"
                }
                $line = $pending.GetAwaiter().GetResult()
                if ($null -eq $line) { break }
                if ($line.StartsWith('data:')) {
                    $data.Add(($line.Substring(5) -replace '^ ', ''))
                } elseif ($line -eq '' -and $data.Count -gt 0) {
                    $candidate = ConvertFrom-Json -InputObject ($data -join "`n")
                    $data.Clear()
                    if ($null -ne $candidate.id -and $candidate.id -eq $payload.id) {
                        $rpc = $candidate
                        break
                    }
                }
            }
        } else {
            throw "Unexpected response Content-Type '$type' for $Method"
        }
        if (-not $rpc -or $rpc.jsonrpc -ne '2.0' -or $null -eq $rpc.id -or $rpc.id -ne $payload.id) {
            throw "No matching JSON-RPC response for $Method"
        }
        if ($null -ne $rpc.error) {
            throw ('{0}: JSON-RPC {1}: {2}' -f $Method, $rpc.error.code, $rpc.error.message)
        }
        if ($null -eq $rpc.result) { throw "Missing JSON-RPC result for $Method" }
        return $rpc.result
    } catch {
        if ($cancel.IsCancellationRequested) { throw "$Method timed out after $TimeoutSec seconds at $endpoint" }
        throw
    } finally {
        if ($null -ne $reader) { $reader.Dispose() }
        if ($null -ne $response) { $response.Dispose() }
        $req.Dispose()
        $cancel.Dispose()
    }
}

function Call-OcrTool {
    param([string] $Name, [hashtable] $Arguments, [int] $TimeoutSec = $CheckTimeoutSec)
    $result = Send-Mcp -Method 'tools/call' -Params @{ name = $Name; arguments = $Arguments } -TimeoutSec $TimeoutSec
    $textBlocks = @($result.content | Where-Object { $_.type -eq 'text' } | ForEach-Object { $_.text })
    if ($result.isError -eq $true) { throw ("{0}: {1}" -f $Name, ($textBlocks -join ' ')) }
    if ($null -ne $result.structuredContent) { return $result.structuredContent }
    if ($textBlocks.Count -eq 0) { throw "$Name returned no structured result or JSON text" }
    return (ConvertFrom-Json -InputObject ($textBlocks -join "`n"))
}

function Assert-ToolSuccess {
    param($Result, [string] $Call)
    if ($Result.success -isnot [bool] -or -not $Result.success) {
        $code = $Result.error_code
        $detail = $Result.error
        if (-not $detail -and $Result.upstream) {
            $code = $Result.upstream.error_code
            $detail = $Result.upstream.error
            if (-not $detail -and $Result.upstream.model_present -eq $false) {
                $detail = "Configured model '$($Result.model)' is not listed by the upstream."
            }
        }
        if (-not $detail -and $Result.pages) {
            $failed = @($Result.pages | Where-Object { $_.success -ne $true })
            if ($failed.Count -gt 0) {
                $code = $failed[0].error_code
                $detail = $failed[0].error
            }
        }
        if (-not $detail) { $detail = 'Tool did not report success.' }
        if ($code) { $detail = "[$code] $detail" }
        throw "${Call}: $detail"
    }
}

$stageNames = @('', 'MCP handshake', 'OvisOCR3 upstream', 'Single-page OCR')
try {
    Add-Type -AssemblyName System.Net.Http
    $handler = [System.Net.Http.HttpClientHandler]::new()
    $handler.UseProxy = $false
    $handler.AllowAutoRedirect = $false
    $client = [System.Net.Http.HttpClient]::new($handler)
    $client.Timeout = [System.Threading.Timeout]::InfiniteTimeSpan

    $init = Send-Mcp -Method 'initialize' -Params @{
        protocolVersion = '2025-11-25'
        capabilities = @{}
        clientInfo = @{ name = 'ocr-mcp-powershell-smoke-test'; version = '1.0.0' }
    }
    if ($init.protocolVersion -notin @('2025-03-26', '2025-06-18', '2025-11-25') -or -not $init.serverInfo.name) {
        throw "Unsupported or incomplete initialize result (protocol: '$($init.protocolVersion)')."
    }
    $state.Version = $init.protocolVersion
    Send-Mcp -Method 'notifications/initialized' -Notification
    $listed = Send-Mcp -Method 'tools/list'
    $names = @($listed.tools | ForEach-Object { $_.name })
    foreach ($tool in @('get_status', 'process_document')) {
        if ($tool -notin $names) { throw "Required tool '$tool' is not exposed." }
    }
    Write-Host "[1/3] PASS MCP handshake ($($init.serverInfo.name), $($state.Version))"

    $stage = 2
    $status = Call-OcrTool -Name 'get_status' -Arguments @{ check_upstream = $true }
    Assert-ToolSuccess -Result $status -Call 'get_status'
    if ($status.upstream_checked -ne $true -or $status.upstream.success -ne $true -or
        $status.upstream.model_present -ne $true) {
        throw 'get_status did not confirm that the configured model is present.'
    }
    Write-Host "[2/3] PASS OvisOCR3 upstream (model: $($status.model))"

    $stage = 3
    $path = $SourcePath
    if (-not [IO.Path]::IsPathRooted($path)) {
        if (-not $status.document_root) { throw 'get_status did not provide OCR_DOCUMENT_ROOT. Use an absolute server-local path.' }
        $path = [IO.Path]::Combine($status.document_root, $path)
    }
    $isPdf = [IO.Path]::GetExtension($path) -ieq '.pdf'
    $argsForOcr = @{ source_path = $path; backend = 'ovisocr3'; ocr_mode = 'text' }
    if ($isPdf) {
        $argsForOcr.pages = @($Page)
        $argsForOcr.dpi = $Dpi
        $argsForOcr.pdf_strategy = 'ocr'
    } elseif ($Page -ne 1) {
        throw '-Page can only select a page in a PDF.'
    }
    $ocrClock = [Diagnostics.Stopwatch]::StartNew()
    $ocr = Call-OcrTool -Name 'process_document' -Arguments $argsForOcr -TimeoutSec $OcrTimeoutSec
    Assert-ToolSuccess -Result $ocr -Call 'process_document'
    $label = 'image'
    $recognized = [string]$ocr.text
    if ($isPdf) {
        $pages = @($ocr.pages)
        if ($pages.Count -ne 1 -or $ocr.processed_pages -ne 1 -or $ocr.failed_pages -ne 0 -or
            $pages[0].page -ne $Page -or $pages[0].method -ne 'ocr' -or $pages[0].success -ne $true) {
            throw "The response did not confirm OCR on exactly PDF page $Page."
        }
        $recognized = [string]$pages[0].text
        $label = "PDF page $Page at $Dpi DPI"
    }
    if ([string]::IsNullOrWhiteSpace($recognized)) { throw 'OCR returned no text. Use a page with clear text.' }
    if (-not [string]::IsNullOrWhiteSpace($ExpectedText)) {
        $actual = ($recognized -replace '\s+', ' ').Trim()
        $expected = ($ExpectedText -replace '\s+', ' ').Trim()
        if ($actual.IndexOf($expected, [StringComparison]::OrdinalIgnoreCase) -lt 0) {
            throw 'OCR output did not contain the expected text. Use -ShowText to inspect the result.'
        }
        $label += '; expected text matched'
    }
    Write-Host ('[3/3] PASS Single-page OCR ({0}, {1:N1}s, {2} chars)' -f $label, $ocrClock.Elapsed.TotalSeconds, $recognized.Length)
} catch {
    $exitCode = $stage
    [Console]::Error.WriteLine(('[{0}/3] FAIL {1}: {2}' -f $stage, $stageNames[$stage], $_.Exception.Message))
    if ($stage -lt 3) {
        for ($skipped = $stage + 1; $skipped -le 3; $skipped++) {
            Write-Host ('[{0}/3] SKIP {1}' -f $skipped, $stageNames[$skipped])
        }
    }
} finally {
    if ($ShowText -and -not [string]::IsNullOrWhiteSpace($recognized)) { Write-Output $recognized }
    if ($null -ne $client) { $client.Dispose() }
    elseif ($null -ne $handler) { $handler.Dispose() }
}
exit $exitCode

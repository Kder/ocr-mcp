# Windows 本地官方 PaddleOCR-VL-1.8 MCP

使用官方 `paddleocr_mcp` 和 PaddleOCR 3.8 流水线，复用 Lemonade 自带的
Vulkan llama.cpp。此目录的依赖与主项目隔离，无需启动 Lemonade 主服务。

| 阶段 | 实现 |
| --- | --- |
| PDF 渲染、版面分析、阅读顺序、裁剪与变形矫正 | 官方 PaddleOCR / PP-DocLayoutV4，CPU |
| 区域文字、表格、公式识别 | 已有的 PaddleOCR-VL-1.8 GGUF + mmproj，Radeon 8060S Vulkan |
| Markdown / HTML 表格整合 | 官方 PaddleOCR 流水线 |
| Agent 工具 | 官方 MCP 的 `paddleocr_vl` |

识别权重直接读取 `D:\Models\PaddleOCR-VL-1.8-GGUF` 中的两个 GGUF 文件。
`D:\Models\PaddleOCR-VL-1.8` 中的 safetensors 在此运行方式下无需加载或复制。
PP-DocLayoutV4 约 130 MiB，首次初始化自动下载至 `runtime\paddlex\official_models`。
缓存、日志和环境均留在此目录；安装完成和模型缓存齐备后，文档推理只访问本机。

## 启动

首次安装或重新安装依赖：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File D:\Programs\ocr-mcp\deploy\paddleocr-vl\Install.ps1
```

以 HTTP MCP 运行（保持该终端运行，Ctrl+C 停止）：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File D:\Programs\ocr-mcp\deploy\paddleocr-vl\Start.ps1 -Http
```

- MCP 地址：`http://127.0.0.1:8119/mcp`
- 底层识别地址：`http://127.0.0.1:8118/v1`，仅供流水线调用。
- 启动器自动启动 llama.cpp；若相同模型已在 8118 服务则复用，停止时仅清理自己启动的后端。
- 默认不带 `-Http` 时使用 stdio，供 Agent 自动启动。首次模型初始化可能较慢。

## 接入 Agent

Codex 使用本目录 `codex.toml` 中的配置，追加到用户的 `%USERPROFILE%\.codex\config.toml`。
该配置使用 stdio 自动启动整套流水线，并设置启动与工具超时。
若需要连接已启动的 HTTP 服务，可改用：

```toml
[mcp_servers.paddleocr]
url = "http://127.0.0.1:8119/mcp"
startup_timeout_sec = 180
tool_timeout_sec = 1200
```

Claude / 其他支持 `mcpServers` 的主机参考 `mcp.json`。修改配置后重启 MCP 主机。
stdio 与 HTTP MCP 二选一即可，避免重复加载版面模型。

调用示例：

```json
{
  "input_data": "D:/Documents/scan.pdf",
  "return_images": false,
  "output_mode": "detailed"
}
```

工具名为 `paddleocr_vl`；输入支持本地图片和 PDF 绝对路径。默认返回图片内容会增加
上下文占用，纯文字和表格任务建议 `return_images=false`。
HTTP MCP 仅监听本机；本地模式按官方行为可读取运行账户可访问的文件。

## 已完成验证

2026-12-06，Windows / Radeon 8060S：

- MCP 初始化与工具发现成功，工具为 `paddleocr_vl`。
- 合成中文合同图片：10.60 秒，正确返回中文正文及 3×3 表格。
- 合成两页扫描 PDF：8.88 秒，返回两页正文及 HTML 表格，`Pages: 2`。
- 上述为小型样本的单次实测，包含首次识别预热，不代表复杂文档吞吐。

官方 MCP 当前把多页 Markdown 顺次拼接，不会自动调用 `restructure_pages` 执行
跨页续表合并或标题层级重建。此部署保留官方行为。

PyPI `paddleocr-mcp==0.8.5` 尚未加入 1.8 选择逻辑，因此 requirements 固定到
官方仓库提交 `5cf92330404ea5860077b488557bdce2268e980e` 的 MCP 子目录。
没有修改官方 MCP 源码，也没有修改主项目现有 OCR 后端。

官方说明：

- https://www.paddleocr.ai/main/version3.x/integrations/mcp_server.html
- https://www.paddleocr.ai/main/en/version3.x/pipeline_usage/PaddleOCR-VL.html

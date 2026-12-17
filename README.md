# agent1127

文献证据助手从本地论文 PDF 检索原文、核对页面并回答问题。答案附带文件名、PDF 页码和经过校验的引文。

## 安装

在仓库目录中运行以下命令，建议使用 Python 3.10 或更新版本。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

安装后可以直接运行 `.\.venv\Scripts\python.exe -m evals` 体验离线评测。评测会自动生成两份示例 PDF。

## 提取 PDF 文本

把文字可复制的论文 PDF 放进本地 `papers` 文件夹，或者传入单份 PDF 的路径。

```powershell
.\.venv\Scripts\python.exe -m paper_agent extract .\papers
.\.venv\Scripts\python.exe -m paper_agent extract ".\papers\paper.pdf"
```

输出按文件和页码排列。页码从 PDF 的第一页开始计数。空白页和纯扫描页仍有页码，输出为 `(No extractable text)`。目录模式读取该目录下的 PDF 文件。

## 搜索关键词或短语

```powershell
.\.venv\Scripts\python.exe -m paper_agent search .\papers "external validation"
```

搜索不区分大小写，跨行的连续短语也能命中。结果列出文件名、页码，以及每个命中页上第一处匹配及其前后文本。当前按字面匹配，查询词应使用论文中的语言和措辞。

## 向论文提问

在 PowerShell 中，将 OpenAI API 密钥设置到当前终端的环境变量，再运行 `ask`。

```powershell
$apiKey = Read-Host 'OpenAI API key' -AsSecureString
$env:OPENAI_API_KEY = [System.Net.NetworkCredential]::new('', $apiKey).Password
.\.venv\Scripts\python.exe -m paper_agent ask .\papers "论文用了哪些数据集做外部验证？"
.\.venv\Scripts\python.exe -m paper_agent ask .\papers "论文用了哪些数据集做外部验证？" --trace
```

`ask` 默认使用 `gpt-4.1-mini`，可用 `--model` 指定支持 Responses API 工具调用和结构化输出的模型。模型先用 `search_papers` 选词搜索，再调用 `read_page` 核对相关页的全文。搜索无命中或证据有缺口时，模型可以换词重搜或读取其他页。每道问题最多执行 6 次工具调用。额度用完时，模型只能根据已经读过的页面作答。

模型用 JSON 分别返回答案和引文。程序逐条核对引用页是否读过，以及引文是否能在该页找到。通过检查后，程序按 `[文件名, PDF p. 页码]` 输出证据。没有可用证据或模型返回空引文列表时，程序提示证据不足。引文无法核对时会报告错误。

`--trace` 将搜索词、命中数、读取的页码以及停止原因写到标准错误流。答案和引文仍输出到标准输出。

`ask` 会把问题、命中片段和选中页的提取文本发送给 OpenAI API。`extract` 和 `search` 在本地运行。

## 运行固定评测

评测用两份自动生成的示例 PDF 和 10 道固定题，包含 7 道有依据的题和 3 道证据不足的题。有答案的题检查答案要点、文件和页码、关键引文。证据不足的题检查程序是否提示证据不足且不输出引文。

```powershell
.\.venv\Scripts\python.exe -m evals
```

默认模式使用预设的模型响应，运行实际的 PDF 提取、工具调用循环和引文校验。配置 `OPENAI_API_KEY` 后，可用以下命令让真实模型回答同一批题。两种模式都会逐题显示结果，有失败时返回非零退出码。

```powershell
.\.venv\Scripts\python.exe -m evals --live
```

离线演示中，`lane-external` 会先用 `cross-dataset check` 搜索，再改用 `external validation`，读出 `lane-detection.pdf` 第 3 页的 HarborRoad。离线通过率反映这些固定场景下的程序行为。在线评分按预设要点和引文匹配，开放式回答仍需结合原文判断。

## 运行测试

```powershell
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest
```

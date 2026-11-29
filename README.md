# agent1127

文献证据助手从本地论文 PDF 读取文本，并按关键词或短语搜索原文。提取和搜索结果都标明 PDF 页码。

## 安装

在仓库目录中运行以下命令，建议使用 Python 3.10 或更新版本。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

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
```

`ask` 默认使用 `gpt-4.1-mini`，可用 `--model` 指定支持 Responses API 工具调用的模型。模型先用 `search_papers` 选词搜索，再调用 `read_page` 核对相关页的全文。回答使用 `[文件名, PDF p. 页码]` 标注出处，并附短引文。搜索无命中或选中的页没有可用正文时，程序会提示证据不足。

`ask` 会把问题、命中片段和选中页的提取文本发送给 OpenAI API。`extract` 和 `search` 在本地运行。

## 运行测试

```powershell
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest
```

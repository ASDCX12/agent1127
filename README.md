# agent1127

文献证据助手从本地论文 PDF 读取文本，并保留原始 PDF 页码。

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

## 运行测试

```powershell
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest
```

# 文档翻译智能体 ORIGINAL 部署包

内网 MinerU Hybrid high 负责识别文字、表格和图片素材。DeepSeek V4 负责并发翻译及基于同页上下文的补译。译文写回 MinerU 的字段，由 DocVortex 以 ORIGINAL 版式导出。此包提供 PDF 命令行、同名图片批量导出和 HTTP API。

## 1. 安装与配置

使用 Python 3.12，在解压后包含 `src` 的目录中执行。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-original.txt
cp .env.example .env
```

Windows PowerShell 使用 `py -3.12 -m venv .venv`、`& .\.venv\Scripts\python.exe -m pip install -r requirements-original.txt` 和 `Copy-Item .env.example .env`。下文命令中的 Python 同样替换为 `& .\.venv\Scripts\python.exe`。

打开 `.env`，填写实际的 `LLM_API_KEY`。如果新环境使用其他内网服务，修改 `MINERU_BASE_URL` 和 `LLM_BASE_URL`。模板提供当前项目使用的内网地址。运行机器需要能够访问这两个服务。MinerU 接口若要求鉴权，填写 `MINERU_API_KEY`。服务端模型及算力由这些接口提供。隔离环境可从可用的软件源或 wheel 目录安装依赖。

依赖文件锁定 DocVortex 0.7.2 并在当前 Python 环境安装其排版运行库。配置模板已选择随包提供的 Go Noto 字体，授权和来源见 `assets/fonts`。

## 2. 翻译文件

```bash
.venv/bin/python -m src.cli -i '输入/发票.pdf' -o '输出/发票_zh.pdf' -t zh --debug
```

默认使用 `pdf_original`。可用 `--mode pdf_both` 同时输出 ORIGINAL 和重排阅读版。源语种默认由翻译层判断。省略 `-s` 时发送给 MinerU 的语种提示是 `ch`。已知泰语来源时可传 `-s th`。目标语种 `-t` 支持配置中的语言代码，例如 `zh`、`en`、`es`、`th`、`de`、`fr`、`ru`、`tr` 和 `pl`。

## 3. 同名输出图片

```bash
.venv/bin/python translate_images.py -i '测试-图片' -o '测试-图片-译文' -t zh
```

输入可以是一张图片或图片目录，格式为 JPG、PNG 或 WebP。成品使用输入文件名和格式，并保留原图的显示像素尺寸。批处理中的 MinerU 默认为 2 并发，读取超时 90 秒。DeepSeek 并发上限和请求速率由 `.env` 控制，默认是整批最多 8 个并发、每秒 4 次请求。图片解析或渲染失败时会打印对应文件和错误。

## 4. HTTP 接口

```bash
.venv/bin/python -m uvicorn src.api:app --host 127.0.0.1 --port 8080
curl -fsS 'http://127.0.0.1:8080/api/v1/translate' \
    -F 'file=@输入/发票.pdf' -F 'target_lang=zh' -o '发票_zh.pdf'
```

`GET /health` 可核对进程和服务配置。`POST /api/v1/translate` 默认返回 PDF，可提交 `return_file=false` 获取逐页状态和耗时。

## 5. 解析参数

默认 `MINERU_API_MODE=v1_tasks`，调用 MinerU 4.x 主 API Server/Router 的 `/v1/tasks` JSON 接口。旧版 `POST /file_parse` 可设 `MINERU_API_MODE=legacy`。图片会先转成单页 PDF；旧版默认表单字段如下。

```ini
backend=hybrid-engine
effort=high
parse_method=auto
lang_list=ch
table_enable=true
formula_enable=false
image_analysis=false
return_middle_json=true
return_images=true
return_md=false
response_format_zip=false
```

MinerU 4.x 主 API Server/Router 的 `/v1/tasks` JSON 接口可设置：

```ini
MINERU_API_MODE=v1_tasks
MINERU_V1_TIER=standard
```

此模式以 JSON 创建 task，再按回执 PUT 文件、轮询状态并下载结果 ZIP。`MINERU_BASE_URL` 应指向 API Server/Router 根地址，不要附加 `/v1/tasks`。

若部署的是独立 `file-parse-server` wrapper，则设置 `MINERU_API_MODE=v1_file_parse`。它通过 multipart 调用 `/v1/file_parse`，同步成功时直接返回 ZIP，等待超时则返回 202 状态 JSON；主 API Server/Router 本身不提供这个路由。两种 4.x API 都不提供旧版 `model_output`，所以不能用于依赖该字段的 `pdf_overlay` OCR 路径；可继续使用 legacy 接口或配置独立 OCR 服务。

普通 MinerU 请求的连接超时为 5 秒，读取/任务等待时限由 `MINERU_TIMEOUT` 配置。数据和输出路径可在新环境中自行指定。签章、二维码及 Logo 的重建取决于 MinerU 是否返回相应素材；建议对照原件核对金额、编号及识别不清的字段。

## 6. 验证

LLM 日志逐请求记录模型、HTTP 状态和耗时；每批另记录字段数、API 调用数、缓存命中数和总耗时，不记录提示词、API Key 或请求 URL。

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_mineru_client.py' -v
.venv/bin/python -m unittest discover -s tests -p 'test_official_direct.py' -v
.venv/bin/python -m unittest discover -s tests -p 'test_bbox.py' -v
```

源码保留项目已有的可选后端和备用模式。需运行这些模式时，按需安装对应的 `requirements-*.txt`，并提供各自服务配置或模型权重。

"""全局配置管理模块，支持环境变量与配置文件自动加载。"""
import os
from typing import Optional
from pydantic import Field

try:
    from pydantic_settings import BaseSettings, SettingsConfigDict

    class _BaseConfig(BaseSettings):
        model_config = SettingsConfigDict(
            env_file=(".env", ".env.local"),
            env_file_encoding="utf-8",
            extra="ignore"
        )
except ImportError:
    from pydantic import BaseModel

    class _BaseConfig(BaseModel):
        """当未安装 pydantic-settings 时的纯 BaseModel 降级基类。"""
        def __init__(self, **kwargs):
            # 简易加载 .env
            env_dict = {}
            for env_path in (".env", ".env.local"):
                if os.path.exists(env_path):
                    try:
                        with open(env_path, "r", encoding="utf-8") as f:
                            for line in f:
                                line = line.strip()
                                if line and not line.startswith("#") and "=" in line:
                                    k, v = line.split("=", 1)
                                    env_dict[k.strip()] = v.strip().strip("'\"")
                    except Exception:
                        pass
            # 合并 os.environ
            env_dict.update(os.environ)

            # 字段属性转换
            model_fields = self.model_fields if hasattr(self, "model_fields") else self.__fields__
            for name in model_fields:
                if name in env_dict and name not in kwargs:
                    val = env_dict[name]
                    # 基本类型转换
                    if val.lower() in ("true", "1"):
                        kwargs[name] = True
                    elif val.lower() in ("false", "0"):
                        kwargs[name] = False
                    elif val.isdigit():
                        kwargs[name] = int(val)
                    else:
                        kwargs[name] = val
            super().__init__(**kwargs)


class AppSettings(_BaseConfig):
    # 基础运行配置
    DEBUG: bool = Field(default=True, description="保存官方布局诊断和逐页处理记录")
    OUTPUT_DIR: str = Field(default="output", description="结果默认输出目录")
    RECONSTRUCT_MODE: str = Field(
        default="pdf_original",
        description="PDF 输出模式：pdf_original、pdf_reflow、pdf_both、pdf_overlay 或 pdf_ocr_overlay",
    )

    # MinerU parsing service
    MINERU_BASE_URL: str = Field(default="http://localhost:8011", description="MinerU 解析服务基础地址")
    MINERU_API_KEY: Optional[str] = Field(default="053b9a3a6a153ea4be955ee66157cbe1c5c71f1837b61ea8aabdd41170ad7a92", description="MinerU 鉴权 Key（如有）")
    MINERU_API_MODE: str = Field(
        default="v1_file_parse", description="MinerU 接口模式：legacy、v1_file_parse 或 v1_tasks"
    )
    MINERU_V1_TIER: str = Field(default="standard", description="MinerU 4.x PDF/图片解析档位")
    MINERU_SCAN_BACKEND: str = Field(default="hybrid-engine", description="扫描页及图片默认解析后端")
    MINERU_SCAN_EFFORT: str = Field(default="high", description="扫描页及图片的 Hybrid 解析强度")
    MINERU_TIMEOUT: int = Field(default=300, description="MinerU 请求超时时间（秒）")
    MINERU_OCR_SSH_HOST: Optional[str] = Field(default=None, description="纯 OCR worker 的内网 SSH 主机")
    MINERU_OCR_CONTAINER: Optional[str] = Field(default=None, description="纯 OCR 使用的 MinerU 容器")
    MINERU_RENDER_PYTHON: Optional[str] = Field(default=None, description="官方 PDF 渲染环境的 Python 路径")
    MINERU_RENDER_FONT: Optional[str] = Field(default=None, description="官方 PDF 渲染的本地 Unicode 回退 TTF")

    TRANSLATION_PROVIDER: str = Field(default="llm", description="翻译后端: dedicated / llm / hy_mt")
    TRANSLATION_URL: str = Field(default="http://172.27.37.9:18002/v1/translate")
    TRANSLATION_RESPONSE_FIELD: str = Field(default="", description="可选的译文数组字段路径，如 data.translated_text")
    TRANSLATION_WORKERS: int = Field(default=8, ge=1, le=32, description="翻译请求并发数")
    HY_MT_MODEL_DIR: Optional[str] = Field(default=None, description="本机 HY-MT1.5 MLX 权重目录")
    HY_MT_FALLBACK_ON_TIMEOUT: bool = Field(default=False, description="专用接口超时后用 HY-MT 补译")

    # LLM 翻译服务配置 (兼容 OpenAI 规范，如 vLLM / Ollama / LiteLLM)
    LLM_BASE_URL: str = Field(default="http://localhost:8000/v1", description="LLM 翻译服务接口地址")
    LLM_API_KEY: str = Field(default="EMPTY", description="LLM API Key")
    LLM_MODEL: str = Field(default="deepseek-v4", description="用于翻译的大语言模型名称")
    LLM_TEMPERATURE: float = Field(default=0.1, description="生成随机度，翻译任务需低温保证确定性")
    LLM_MAX_TOKENS: int = Field(default=32768, description="llm max tokens")
    LLM_TIMEOUT: int = Field(default=90, description="翻译请求超时时间（秒）")
    LLM_BATCH_SIZE: int = Field(default=12, ge=1, description="单次请求翻译的行块批次大小")
    LLM_MAX_QPS: float = Field(default=4.0, description="LLM 请求最大 QPS 限流")
    LLM_CACHE_ENABLED: bool = Field(default=True, description="是否启用本地 SQLite 翻译缓存")
    LLM_CACHE_DB: str = Field(default=".cache/translation_cache.db", description="翻译缓存 SQLite 文件路径")

    # 翻译语言默认值
    DEFAULT_TARGET_LANG: str = Field(default="zh", description="默认目标语言代码: zh, en, etc.")


# 单例全局配置
settings = AppSettings()


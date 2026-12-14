"""翻译数据交换协议模型。"""
from __future__ import annotations
from typing import List, Optional
from pydantic import BaseModel, Field
from src.schemas.bbox import BBox


class TranslationItem(BaseModel):
    """单个待翻译单元（行或段落）。"""
    id: str = Field(..., description="全局唯一追踪ID")
    page_idx: int = Field(default=0, description="所属页码")
    source_text: str = Field(..., description="原文")
    source_lang: Optional[str] = Field(default=None, description="该字段的源语种提示")
    outcome: str = ""
    target_text: Optional[str] = Field(default=None, description="译文")
    bbox: BBox = Field(..., description="对应的几何包围盒")
    block_type: str = Field(default="text", description="文本类型: text, title, table_cell, etc.")


class TranslationBatchRequest(BaseModel):
    """批量翻译请求结构。"""
    doc_type: str = Field(default="auto", description="可选文档领域提示，默认 auto（自动适配）")
    source_lang: str = Field(default="auto", description="源语言 (如 es, en, zh)")
    target_lang: str = Field(default="zh", description="目标语言")
    glossary: List[dict] = Field(default_factory=list, description="术语表，包含 source/target 字段")
    items: List[TranslationItem] = Field(default_factory=list, description="待翻译项列表")


class TranslationBatchResponse(BaseModel):
    """批量翻译响应结构。"""
    items: List[TranslationItem] = Field(default_factory=list)
    model: str = Field(default="", description="使用的模型名称")
    cost_time_ms: float = Field(default=0.0)
    fallback_translated: int = Field(default=0, description="超时后由本机后端成功补译的字段数")

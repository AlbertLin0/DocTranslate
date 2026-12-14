"""包围盒（Bounding Box）模型与空间几何计算工具。"""
from __future__ import annotations
from typing import List, Tuple, Optional, Union
from pydantic import BaseModel, Field


class BBox(BaseModel):
    """矩形包围盒：[x0, y0, x1, y1]，以图像左上角为原点 (0, 0)。"""
    x0: float = Field(..., description="左侧 X 坐标")
    y0: float = Field(..., description="顶部 Y 坐标")
    x1: float = Field(..., description="右侧 X 坐标")
    y1: float = Field(..., description="底部 Y 坐标")

    @property
    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    @property
    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center_x(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def center_y(self) -> float:
        return (self.y0 + self.y1) / 2.0

    def as_int_tuple(self) -> Tuple[int, int, int, int]:
        """返回四舍五入后的整数坐标 (x0, y0, x1, y1)。"""
        return int(round(self.x0)), int(round(self.y0)), int(round(self.x1)), int(round(self.y1))

    def as_list(self) -> List[float]:
        return [self.x0, self.y0, self.x1, self.y1]

    def dilate(self, margin: float, max_w: Optional[float] = None, max_h: Optional[float] = None) -> BBox:
        """向外膨胀指定像素边距，可限制最大边界。"""
        new_x0 = max(0.0, self.x0 - margin)
        new_y0 = max(0.0, self.y0 - margin)
        new_x1 = self.x1 + margin
        new_y1 = self.y1 + margin
        if max_w is not None:
            new_x1 = min(max_w, new_x1)
        if max_h is not None:
            new_y1 = min(max_h, new_y1)
        return BBox(x0=new_x0, y0=new_y0, x1=new_x1, y1=new_y1)

    def scale(self, scale_x: float, scale_y: float) -> BBox:
        """坐标缩放变换。"""
        return BBox(
            x0=self.x0 * scale_x,
            y0=self.y0 * scale_y,
            x1=self.x1 * scale_x,
            y1=self.y1 * scale_y
        )

    def intersects(self, other: BBox) -> bool:
        """判断是否与另一 BBox 相交。"""
        return not (
            self.x1 <= other.x0 or
            self.x0 >= other.x1 or
            self.y1 <= other.y0 or
            self.y0 >= other.y1
        )

    def intersection(self, other: BBox) -> Optional[BBox]:
        """计算交集。若无交集返回 None。"""
        ix0 = max(self.x0, other.x0)
        iy0 = max(self.y0, other.y0)
        ix1 = min(self.x1, other.x1)
        iy1 = min(self.y1, other.y1)
        if ix0 < ix1 and iy0 < iy1:
            return BBox(x0=ix0, y0=iy0, x1=ix1, y1=iy1)
        return None

    def union(self, other: BBox) -> BBox:
        """计算外接并集矩形。"""
        return BBox(
            x0=min(self.x0, other.x0),
            y0=min(self.y0, other.y0),
            x1=max(self.x1, other.x1),
            y1=max(self.y1, other.y1)
        )

    @classmethod
    def from_xywh(cls, x: float, y: float, w: float, h: float) -> BBox:
        """从 (x, y, w, h) 构建。"""
        return cls(x0=x, y0=y, x1=x + w, y1=y + h)

    @classmethod
    def from_sequence(cls, seq: Union[List[float], Tuple[float, ...]]) -> BBox:
        """
        从序列构建。支持:
        - [x0, y0, x1, y1]
        - [[x0, y0], [x1, y0], [x1, y1], [x0, y1]] (多边形四点)
        """
        if len(seq) == 4 and isinstance(seq[0], (int, float)):
            x0, y0, x1, y1 = seq
            return cls(
                x0=min(float(x0), float(x1)),
                y0=min(float(y0), float(y1)),
                x1=max(float(x0), float(x1)),
                y1=max(float(y0), float(y1))
            )
        elif len(seq) == 4 and isinstance(seq[0], (list, tuple)):
            xs = [float(pt[0]) for pt in seq]
            ys = [float(pt[1]) for pt in seq]
            return cls(x0=min(xs), y0=min(ys), x1=max(xs), y1=max(ys))
        raise ValueError(f"无法从序列解析 BBox: {seq}")

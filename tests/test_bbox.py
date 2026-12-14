"""BBox 空间几何计算单元测试。"""
import unittest
from src.schemas.bbox import BBox


class TestBBox(unittest.TestCase):
    def test_bbox_basic_properties(self):
        box = BBox(x0=10, y0=20, x1=110, y1=70)
        self.assertEqual(box.width, 100)
        self.assertEqual(box.height, 50)
        self.assertEqual(box.area, 5000)
        self.assertEqual(box.center_x, 60)
        self.assertEqual(box.center_y, 45)
        self.assertEqual(box.as_int_tuple(), (10, 20, 110, 70))

    def test_bbox_dilate(self):
        box = BBox(x0=10, y0=20, x1=50, y1=60)
        dilated = box.dilate(5, max_w=100, max_h=100)
        self.assertEqual(dilated.x0, 5)
        self.assertEqual(dilated.y0, 15)
        self.assertEqual(dilated.x1, 55)
        self.assertEqual(dilated.y1, 65)

    def test_bbox_intersection_and_union(self):
        b1 = BBox(x0=0, y0=0, x1=50, y1=50)
        b2 = BBox(x0=30, y0=30, x1=80, y1=80)
        self.assertTrue(b1.intersects(b2))

        inter = b1.intersection(b2)
        self.assertIsNotNone(inter)
        self.assertEqual((inter.x0, inter.y0, inter.x1, inter.y1), (30, 30, 50, 50))

        union = b1.union(b2)
        self.assertEqual((union.x0, union.y0, union.x1, union.y1), (0, 0, 80, 80))

    def test_bbox_from_sequence(self):
        b1 = BBox.from_sequence([10, 20, 100, 200])
        self.assertEqual(b1.width, 90)
        self.assertEqual(b1.height, 180)

        poly = [[10, 20], [100, 20], [100, 200], [10, 200]]
        b2 = BBox.from_sequence(poly)
        self.assertEqual((b2.x0, b2.y0, b2.x1, b2.y1), (10, 20, 100, 200))


if __name__ == "__main__":
    unittest.main()

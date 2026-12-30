"""
轻量化部分卷积模块与 Ultralytics 运行时注册器 (custom_modules.py)
=====================================================================
设计目的（对应 v3 主模型改进）：
  1) PartialConv (PConv, FasterNet CVPR 2023)：
     仅对输入特征的前 1/4 通道执行 3×3 空间卷积，其余 3/4 通道零计算直通保留，
     再接 1×1 点卷积融合通道信息——相比普通 3×3 卷积减少约 75% 空间卷积计算量与内存访存开销。
  2) C2f_PConv(c, n=2)：
     输入与输出通道严格相等 (c_in == c_out == c)，一方面天然契合 Ultralytics 所有版本
     parse_model 的通道推导规则，另一方面所有算子仅使用标准 Slice / Conv / Concat / Add，
     可 100% 导出为干净的静态 Opset 12 ONNX，直接兼容 C++17 ONNX Runtime 引擎。
"""

import torch
import torch.nn as nn


class PConv(nn.Module):
    """FasterNet 部分卷积 (Partial Convolution)：仅对 1/4 通道做 3×3 空间特征提取。"""

    def __init__(self, dim: int, n_div: int = 4):
        super().__init__()
        self.dim_conv = max(4, dim // n_div)
        self.dim_untouched = dim - self.dim_conv
        self.partial_conv3 = nn.Conv2d(self.dim_conv, self.dim_conv, kernel_size=3, stride=1, padding=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 使用显式切片而非 split，确保静态 ONNX 导出算子最简
        x1 = self.partial_conv3(x[:, : self.dim_conv, :, :])
        x2 = x[:, self.dim_conv :, :, :]
        return torch.cat((x1, x2), dim=1)


class PConvBottleneck(nn.Module):
    """基于 PConv + PWConv 的轻量残差瓶颈块（替代标准 C2f 中的双 3×3 重型 Bottleneck）。"""

    def __init__(self, c: int, shortcut: bool = True):
        super().__init__()
        self.pconv = PConv(c, n_div=4)
        self.pw1 = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(c, eps=1e-3, momentum=0.03),
            nn.SiLU(inplace=True),
        )
        self.pw2 = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(c, eps=1e-3, momentum=0.03),
        )
        self.act = nn.SiLU(inplace=True)
        self.add = shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.pw2(self.pw1(self.pconv(x)))
        return self.act(x + y) if self.add else self.act(y)


class C2f_PConv(nn.Module):
    """
    输入输出等通道 (c -> c) 的部分卷积跨阶段特征融合模块。
    在 YAML 中用法：[-1, 1, C2f_PConv, [64, 2]]  (其中 64 为实际缩放后通道数，2 为堆叠块数)。
    """

    def __init__(self, c: int, n: int = 2, shortcut: bool = True):
        super().__init__()
        self.c_half = c // 2
        self.cv1 = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(c, eps=1e-3, momentum=0.03),
            nn.SiLU(inplace=True),
        )
        self.blocks = nn.ModuleList(PConvBottleneck(self.c_half, shortcut=shortcut) for _ in range(n))
        out_in_ch = (2 + n) * self.c_half
        self.cv2 = nn.Sequential(
            nn.Conv2d(out_in_ch, c, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(c, eps=1e-3, momentum=0.03),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.cv1(x)
        y = [z[:, : self.c_half, :, :], z[:, self.c_half :, :, :]]
        for blk in self.blocks:
            y.append(blk(y[-1]))
        return self.cv2(torch.cat(y, dim=1))


def register_custom_modules() -> None:
    """将自定义模块同时注册到 ultralytics.nn.modules 与 ultralytics.nn.tasks 命名空间（训练与导出通用）。"""
    import ultralytics.nn.modules as umods
    import ultralytics.nn.tasks as utasks

    for cls in (PConv, PConvBottleneck, C2f_PConv):
        setattr(umods, cls.__name__, cls)
        setattr(utasks, cls.__name__, cls)

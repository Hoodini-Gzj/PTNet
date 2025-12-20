from typing import Sequence, Tuple, Type, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from torch.nn import LayerNorm
from networks.SwinUNETR import SwinUNETR
from networks.Unet import UNet3D


# from model.DiNTS import TopologyInstance, DiNTS
# from model.Unetpp import BasicUNetPlusPlus
from .modeling import VISTA3D2, Class_Mapping_Classify, Point_Mapping_SAM, SegResNetDS2

# class vista_model(nn.Module):
#     def __init__(self, img_size=(96, 96, 96), in_channels=1, out_channels=2, encoder_embed_dim=48):
#         super().__init__()
#         self.image_encoder = SegResNetDS2(
#             in_channels=in_channels,
#             blocks_down=(1, 2, 2, 4, 4),
#             norm="instance",
#             out_channels=encoder_embed_dim,
#             init_filters=encoder_embed_dim,
#             dsdepth=1,
#         )
#         self.point_head = Point_Mapping_SAM(feature_size=encoder_embed_dim, last_supported=132)
#         self.class_head = Class_Mapping_Classify(
#             n_classes=out_channels,
#             feature_size=encoder_embed_dim,
#             use_mlp=True
#         )
#         self.vista = VISTA3D2(
#             image_encoder=self.image_encoder,
#             class_head=self.class_head,
#             point_head=self.point_head,
#             feature_size=encoder_embed_dim,
#         )
#
#     def forward(self, x_in):
#         return self.vista(x_in)
class vista_model(nn.Module):
    def __init__(self, img_size=(96, 96, 96), in_channels=1, out_channels=2, encoder_embed_dim=48):
        super().__init__()
        self.image_encoder = SegResNetDS2(
            in_channels=in_channels,
            blocks_down=(1, 2, 2, 4, 4),
            norm="instance",
            out_channels=encoder_embed_dim,
            init_filters=encoder_embed_dim,
            dsdepth=1,
        )
        self.point_head = Point_Mapping_SAM(feature_size=encoder_embed_dim, last_supported=132)
        self.class_head = Class_Mapping_Classify(
            n_classes=out_channels,
            feature_size=encoder_embed_dim,
            use_mlp=True
        )
        self.vista = VISTA3D2(
            image_encoder=self.image_encoder,
            class_head=self.class_head,
            point_head=self.point_head,
            feature_size=encoder_embed_dim,
        )

    def forward(self, x_in):
        return self.vista(x_in)
def main():
    # 定义模型
    model = vista_model(
        img_size=(96, 96, 96),
        in_channels=1,
        out_channels=2,      # 二分类
        encoder_embed_dim=48
    )
    # 打印模型结构（可选）
    print(model)
    # 构造一个假输入 (batch=1, channel=1, depth=96, height=96, width=96)
    x = torch.randn(1, 1, 96, 96, 96)
    # 前向推理
    with torch.no_grad():
        out = model(x)

    # 打印输出 shape
    print("Input shape :", x.shape)
    if isinstance(out, (list, tuple)):
        for i, o in enumerate(out):
            print(f"Output {i} shape :", o.shape)
    else:
        print("Output shape:", out.shape)

if __name__ == "__main__":
    main()
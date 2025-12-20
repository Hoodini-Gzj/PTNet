# Overall Mean Dice: 0.8442215054136085,
# Overall STD Dice: 0.050274380771159664,
# Overall Mean Precision: 0.8751751142200322
# Overall STD Precision: 0.03436706382757146,
# Overall Mean Recall: 0.8196428659325443
# Overall STD Recall: 0.08554137886784981,
# Overall Mean IOU: 0.7336405633966563
# Overall STD IOU: 0.07369992678062091
# Overall Mean MSE: 0.007855703198671125
# Overall STD MSE: 0.003243637922040695
# Copyright 2020 - 2021 MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Tuple, Union
from torch.nn import functional as F
import torch
import torch.nn as nn
from torch.nn import init
from monai.networks.blocks import UnetrBasicBlock, UnetrPrUpBlock, UnetrUpBlock
from monai.networks.blocks.dynunet_block import UnetOutBlock
# from monai.networks.nets import ViT##############################Prompt adapter
# from Promptvit import ViT
from networks.Promptvit import ViT##############################Prompt adapter

class UltraLiteUnetrUpBlock(nn.Module):
    def __init__(self, f_in_channels, f_out_channels, skip_in_channels, skip_out_channels):
        super().__init__()

        self.up = nn.ConvTranspose3d(
            f_in_channels, f_out_channels, kernel_size=2, stride=2, bias=False
        )

        self.fuse = nn.Sequential(
            nn.Conv3d(f_out_channels + skip_in_channels, skip_out_channels, kernel_size=1, bias=False),
            # nn.GroupNorm(8, out_channels),
            nn.ReLU(),
        )

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        return self.fuse(x)


# class UNETR(nn.Module):
#     """
#     UNETR based on: "Hatamizadeh et al.,
#     UNETR: Transformers for 3D Medical Image Segmentation <https://arxiv.org/abs/2103.10504>"
#     """
#
#     def __init__(
#         self,
#         in_channels: int,
#         out_channels: int,
#         img_size: Tuple[int, int, int],
#         feature_size: int = 16,
#         hidden_size: int = 768,
#         mlp_dim: int = 3072,
#         num_heads: int = 12,
#         pos_embed: str = "perceptron",
#         norm_name: Union[Tuple, str] = "instance",
#         conv_block: bool = False,
#         res_block: bool = True,
#         dropout_rate: float = 0.0,
#     ) -> None:
#         """
#         Args:
#             in_channels: dimension of input channels.
#             out_channels: dimension of output channels.
#             img_size: dimension of input image.
#             feature_size: dimension of network feature size.
#             hidden_size: dimension of hidden layer.
#             mlp_dim: dimension of feedforward layer.
#             num_heads: number of attention heads.
#             pos_embed: position embedding layer type.
#             norm_name: feature normalization type and arguments.
#             conv_block: bool argument to determine if convolutional block is used.
#             res_block: bool argument to determine if residual block is used.
#             dropout_rate: faction of the input units to drop.
#
#         Examples::
#
#             # for single channel input 4-channel output with patch size of (96,96,96), feature size of 32 and batch norm
#             >>> net = UNETR(in_channels=1, out_channels=4, img_size=(96,96,96), feature_size=32, norm_name='batch')
#
#             # for 4-channel input 3-channel output with patch size of (128,128,128), conv position embedding and instance norm
#             >>> net = UNETR(in_channels=4, out_channels=3, img_size=(128,128,128), pos_embed='conv', norm_name='instance')
#
#         """
#
#         super().__init__()
#
#         if not (0 <= dropout_rate <= 1):
#             raise AssertionError("dropout_rate should be between 0 and 1.")
#
#         if hidden_size % num_heads != 0:
#             raise AssertionError("hidden size should be divisible by num_heads.")
#
#         if pos_embed not in ["conv", "perceptron"]:
#             raise KeyError(f"Position embedding layer of type {pos_embed} is not supported.")
#
#         self.num_layers = 12
#         self.patch_size = (16, 16, 16)
#         self.feat_size = (
#             img_size[0] // self.patch_size[0],
#             img_size[1] // self.patch_size[1],
#             img_size[2] // self.patch_size[2],
#         )
#         self.hidden_size = hidden_size
#         self.classification = False
#         self.vit = ViT(
#             in_channels=in_channels,
#             img_size=img_size,
#             patch_size=self.patch_size,
#             hidden_size=hidden_size,
#             mlp_dim=mlp_dim,
#             num_layers=self.num_layers,
#             num_heads=num_heads,
#             pos_embed=pos_embed,
#             classification=self.classification,
#             dropout_rate=dropout_rate,
#         )
#         self.encoder1 = UnetrBasicBlock(
#             spatial_dims=3,
#             in_channels=in_channels,
#             out_channels=feature_size,
#             kernel_size=3,
#             stride=1,
#             norm_name=norm_name,
#             res_block=res_block,
#         )
#         self.encoder2 = UnetrPrUpBlock(
#             spatial_dims=3,
#             in_channels=hidden_size,
#             out_channels=feature_size * 2,
#             num_layer=2,
#             kernel_size=3,
#             stride=1,
#             upsample_kernel_size=2,
#             norm_name=norm_name,
#             conv_block=conv_block,
#             res_block=res_block,
#         )
#         self.encoder3 = UnetrPrUpBlock(
#             spatial_dims=3,
#             in_channels=hidden_size,
#             out_channels=feature_size * 4,
#             num_layer=1,
#             kernel_size=3,
#             stride=1,
#             upsample_kernel_size=2,
#             norm_name=norm_name,
#             conv_block=conv_block,
#             res_block=res_block,
#         )
#         self.encoder4 = UnetrPrUpBlock(
#             spatial_dims=3,
#             in_channels=hidden_size,
#             out_channels=feature_size * 8,
#             num_layer=0,
#             kernel_size=3,
#             stride=1,
#             upsample_kernel_size=2,
#             norm_name=norm_name,
#             conv_block=conv_block,
#             res_block=res_block,
#         )
#         self.decoder5 = UnetrUpBlock(
#             spatial_dims=3,
#             in_channels=hidden_size,
#             out_channels=feature_size * 8,
#             kernel_size=3,
#             upsample_kernel_size=2,
#             norm_name=norm_name,
#             res_block=res_block,
#         )
#         self.decoder4 = UnetrUpBlock(
#             spatial_dims=3,
#             in_channels=feature_size * 8,
#             out_channels=feature_size * 4,
#             kernel_size=3,
#             upsample_kernel_size=2,
#             norm_name=norm_name,
#             res_block=res_block,
#         )
#         self.decoder3 = UnetrUpBlock(
#             spatial_dims=3,
#             in_channels=feature_size * 4,
#             out_channels=feature_size * 2,
#             kernel_size=3,
#             upsample_kernel_size=2,
#             norm_name=norm_name,
#             res_block=res_block,
#         )
#         self.decoder2 = UnetrUpBlock(
#             spatial_dims=3,
#             in_channels=feature_size * 2,
#             out_channels=feature_size,
#             kernel_size=3,
#             upsample_kernel_size=2,
#             norm_name=norm_name,
#             res_block=res_block,
#         )
#         self.out = UnetOutBlock(spatial_dims=3, in_channels=feature_size, out_channels=out_channels)  # type: ignore
#
#     def proj_feat(self, x, hidden_size, feat_size):
#         x = x.view(x.size(0), feat_size[0], feat_size[1], feat_size[2], hidden_size)
#         x = x.permute(0, 4, 1, 2, 3).contiguous()
#         return x
#
#     def load_from(self, weights):
#         with torch.no_grad():
#             res_weight = weights
#             # copy weights from patch embedding
#             for i in weights["state_dict"]:
#                 print(i)
#             self.vit.patch_embedding.position_embeddings.copy_(
#                 weights["state_dict"]["module.transformer.patch_embedding.position_embeddings_3d"]
#             )
#             self.vit.patch_embedding.cls_token.copy_(
#                 weights["state_dict"]["module.transformer.patch_embedding.cls_token"]
#             )
#             self.vit.patch_embedding.patch_embeddings[1].weight.copy_(
#                 weights["state_dict"]["module.transformer.patch_embedding.patch_embeddings.1.weight"]
#             )
#             self.vit.patch_embedding.patch_embeddings[1].bias.copy_(
#                 weights["state_dict"]["module.transformer.patch_embedding.patch_embeddings.1.bias"]
#             )
#
#             # copy weights from  encoding blocks (default: num of blocks: 12)
#             for bname, block in self.vit.blocks.named_children():
#                 print(block)
#                 block.loadFrom(weights, n_block=bname)
#             # last norm layer of transformer
#             self.vit.norm.weight.copy_(weights["state_dict"]["module.transformer.norm.weight"])
#             self.vit.norm.bias.copy_(weights["state_dict"]["module.transformer.norm.bias"])
#
#     def forward(self, x_in):
#         print(x_in)
#
#
#
#         x, hidden_states_out = self.vit(x_in)
#         enc1 = self.encoder1(x_in)
#         x2 = hidden_states_out[3]
#         enc2 = self.encoder2(self.proj_feat(x2, self.hidden_size, self.feat_size))
#         x3 = hidden_states_out[6]
#         enc3 = self.encoder3(self.proj_feat(x3, self.hidden_size, self.feat_size))
#         x4 = hidden_states_out[9]
#         enc4 = self.encoder4(self.proj_feat(x4, self.hidden_size, self.feat_size))
#         dec4 = self.proj_feat(x, self.hidden_size, self.feat_size)
#         dec3 = self.decoder5(dec4, enc4)
#         dec2 = self.decoder4(dec3, enc3)
#         dec1 = self.decoder3(dec2, enc2)
#         out = self.decoder2(dec1, enc1)
#         logits = self.out(out)
#         return logits

class MultiScaleConv3D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MultiScaleConv3D, self).__init__()

        # 定义三个不同尺度的卷积层
        self.conv3x3 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv7x7 = nn.Conv3d(in_channels, out_channels, kernel_size=7, padding=3)
        self.conv5x5 = nn.Conv3d(in_channels, out_channels, kernel_size=5, padding=2)

        # 全局最大池化层
        self.global_max_pool = nn.AdaptiveMaxPool3d(1)

        # 通道注意力机制
        self.channel_attention = nn.Sequential(
            nn.Linear(out_channels * 3, out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels * 3),
            nn.Sigmoid()
        )

        # 最后的卷积层
        self.final_conv = nn.Conv3d(out_channels * 3, out_channels, kernel_size=1)

    def forward(self, x):
        # 分别应用不同尺度的卷积层
        out3x3 = self.conv3x3(x)
        out7x7 = self.conv7x7(x)
        out5x5 = self.conv5x5(x)

        # 拼接卷积结果在通道维度上
        multi_scale_features = torch.cat([out3x3, out7x7, out5x5], dim=1)

        # 全局最大池化
        global_max_pooled = self.global_max_pool(multi_scale_features)

        # 压平特征
        global_max_pooled = global_max_pooled.view(global_max_pooled.size(0), -1)

        # 通道注意力机制
        channel_attention_weights = self.channel_attention(global_max_pooled)

        # 将通道注意力乘回特征
        channel_attention_weights = torch.chunk(channel_attention_weights, 3, dim=1)

        # 将通道注意力分别乘回三个卷积结果
        attended_features3x3 = out3x3 * channel_attention_weights[0].view(channel_attention_weights[0].size(0), -1, 1,
                                                                          1, 1)
        attended_features7x7 = out7x7 * channel_attention_weights[1].view(channel_attention_weights[1].size(0), -1, 1,
                                                                          1, 1)
        attended_features5x5 = out5x5 * channel_attention_weights[2].view(channel_attention_weights[2].size(0), -1, 1,
                                                                          1, 1)
        attended_features = torch.cat([attended_features3x3, attended_features7x7, attended_features5x5], dim=1)
        # 最后的卷积层，将通道维度降维成1
        final_output = self.final_conv(attended_features)

        return final_output

class EncoderConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(EncoderConv, self).__init__()

        self.conv = nn.Conv3d(in_ch, out_ch, 3, padding=1)
        self.gn = nn.GroupNorm(out_ch // 4, out_ch)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv(x)
        x = self.gn(x)
        x = self.relu(x)
        return x

class DCN_Conv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, extend_scope, morph, if_offset, device):
        super(DCN_Conv, self).__init__()
        self.offset_conv = nn.Conv3d(in_ch, 3 * 2 * kernel_size, 3, padding=1)
        self.bn = nn.BatchNorm3d(3 * 2 * kernel_size)
        self.kernel_size = kernel_size
        self.device = device

        self.if_offset = if_offset
        self.morph = morph
        self.extend_scope = extend_scope

        self.dcn_conv_x = nn.Conv3d(in_ch, out_ch, kernel_size=(1, 1, kernel_size), stride=(1, 1, kernel_size), padding=0)  #
        self.dcn_conv_y = nn.Conv3d(in_ch, out_ch, kernel_size=(1, kernel_size, 1), stride=(1, kernel_size, 1), padding=0)  #
        self.dcn_conv_z = nn.Conv3d(in_ch, out_ch, kernel_size=(kernel_size, 1, 1), stride=(kernel_size, 1, 1), padding=0)  #

        self.dcn_conv = nn.Conv3d(in_ch, out_ch, kernel_size=kernel_size, stride=kernel_size, padding=0)
        self.gn = nn.GroupNorm(out_ch // 4, out_ch)
        self.relu = nn.ReLU(inplace=True)


    def forward(self, f):
        offset = self.offset_conv(f)
        offset = self.bn(offset)
        offset = torch.tanh(offset)
        input_shape = f.shape

        dcn = DCN(input_shape, self.kernel_size, self.extend_scope, self.morph, self.device)
        deformed_feature = dcn.deform_conv(f, offset, self.if_offset)
        if self.morph == 0:
            x = self.dcn_conv_x(deformed_feature)
            x = self.gn(x)
            x = self.relu(x)
            return x
        elif self.morph == 1:
            x = self.dcn_conv_y(deformed_feature)
            x = self.gn(x)
            x = self.relu(x)
            return x
        else:
            x = self.dcn_conv_z(deformed_feature)
            x = self.gn(x)
            x = self.relu(x)
            return x

class DCN(object):
    def __init__(self, input_shape, kernel_size, extend_scope, morph, device):
        self.num_points = kernel_size
        self.depth = input_shape[2]
        self.width = input_shape[3]
        self.height = input_shape[4]
        self.morph = morph
        self.device = device
        self.extend_scope = extend_scope  # offset (-1 ~ 1) * extend_scope
        self.num_batch = input_shape[0]  # (N,C,D,W,H)
        self.num_channels = input_shape[1]

    '''
    input: offset [N,3*K,D,W,H]
    output: [N,1,K*D,W,H]   coordinate map
    output: [N,1,K,K*W,H]   coordinate map
    output: [N,1,D,W,K*H]   coordinate map
    '''

    def _coordinate_map_3D(self, offset, if_offset):
        # offset
        offset1, offset2 = torch.split(offset, 3 * self.num_points, dim=1)
        z_offset1, y_offset1, x_offset1 = torch.split(offset1, self.num_points, dim=1)
        z_offset2, y_offset2, x_offset2 = torch.split(offset2, self.num_points, dim=1)

        z_center = torch.arange(0, self.depth).repeat([self.width * self.height])
        z_center = z_center.reshape(self.width, self.height, self.depth)
        z_center = z_center.permute(2, 1, 0)
        z_center = z_center.reshape([-1, self.depth, self.width, self.height])
        z_center = z_center.repeat([self.num_points, 1, 1, 1]).float()
        z_center = z_center.unsqueeze(0)

        y_center = torch.arange(0, self.width).repeat([self.height * self.depth])
        y_center = y_center.reshape(self.height, self.depth, self.width)
        y_center = y_center.permute(1, 2, 0)
        y_center = y_center.reshape([-1, self.depth, self.width, self.height])
        y_center = y_center.repeat([self.num_points, 1, 1, 1]).float()
        y_center = y_center.unsqueeze(0)

        x_center = torch.arange(0, self.height).repeat([self.depth * self.width])
        x_center = x_center.reshape(self.depth, self.width, self.height)
        x_center = x_center.permute(0, 1, 2)
        x_center = x_center.reshape([-1, self.depth, self.width, self.height])
        x_center = x_center.repeat([self.num_points, 1, 1, 1]).float()
        x_center = x_center.unsqueeze(0)

        if self.morph == 0:
            z = torch.linspace(0, 0, 1)
            y = torch.linspace(0, 0, 1)
            x = torch.linspace(-int(self.num_points // 2), int(self.num_points // 2), int(self.num_points))
            z, y, x = torch.meshgrid(z, y, x)
            z_spread = z.reshape(-1, 1)
            y_spread = y.reshape(-1, 1)
            x_spread = x.reshape(-1, 1)

            z_grid = z_spread.repeat([1, self.depth * self.width * self.height])
            z_grid = z_grid.reshape([self.num_points, self.depth, self.width, self.height])
            z_grid = z_grid.unsqueeze(0)  # [N*K,D,W,H]

            y_grid = y_spread.repeat([1, self.depth * self.width * self.height])
            y_grid = y_grid.reshape([self.num_points, self.depth, self.width, self.height])
            y_grid = y_grid.unsqueeze(0)  # [N*K*K*K,D,W,H]

            x_grid = x_spread.repeat([1, self.depth * self.width * self.height])
            x_grid = x_grid.reshape([self.num_points, self.depth, self.width, self.height])
            x_grid = x_grid.unsqueeze(0)  # [N*K*K*K,D,W,H]

            z_new = z_center + z_grid
            y_new = y_center + y_grid
            x_new = x_center + x_grid  # [N*K*K*K,D,W,H]

            z_new = z_new.repeat(self.num_batch, 1, 1, 1, 1)
            y_new = y_new.repeat(self.num_batch, 1, 1, 1, 1)
            x_new = x_new.repeat(self.num_batch, 1, 1, 1, 1)

            z_new = z_new.to(self.device)
            y_new = y_new.to(self.device)
            x_new = x_new.to(self.device)

            z_offset1_new = z_offset1.detach().clone()
            y_offset1_new = y_offset1.detach().clone()

            if if_offset:
                z_offset1_new = z_offset1_new.permute(1, 0, 2, 3, 4)
                y_offset1_new = y_offset1_new.permute(1, 0, 2, 3, 4)
                z_offset1 = z_offset1.permute(1, 0, 2, 3, 4)
                y_offset1 = y_offset1.permute(1, 0, 2, 3, 4)
                center = int(self.num_points // 2)
                z_offset1_new[center] = 0
                y_offset1_new[center] = 0
                for index in range(1, center + 1):
                    z_offset1_new[center + index] = z_offset1_new[center + index - 1] + z_offset1[center + index]
                    z_offset1_new[center - index] = z_offset1_new[center - index + 1] + z_offset1[center - index]
                    y_offset1_new[center + index] = y_offset1_new[center + index - 1] + y_offset1[center + index]
                    y_offset1_new[center - index] = y_offset1_new[center - index + 1] + y_offset1[center - index]
                z_offset1_new = z_offset1_new.permute(1, 0, 2, 3, 4).to(self.device)
                y_offset1_new = y_offset1_new.permute(1, 0, 2, 3, 4).to(self.device)
                z_new = z_new.add(z_offset1_new.mul(self.extend_scope))
                y_new = y_new.add(y_offset1_new.mul(self.extend_scope))

                z_new = z_new.reshape([self.num_batch, 1, 1, self.num_points, self.depth, self.width, self.height])
                z_new = z_new.permute(0, 4, 1, 5, 2, 6, 3)
                z_new = z_new.reshape([self.num_batch, self.depth, self.width, self.num_points * self.height])

                y_new = y_new.reshape([self.num_batch, 1, 1, self.num_points, self.depth, self.width, self.height])
                y_new = y_new.permute(0, 4, 1, 5, 2, 6, 3)
                y_new = y_new.reshape([self.num_batch, self.depth, self.width, self.num_points * self.height])

                x_new = x_new.reshape([self.num_batch, 1, 1, self.num_points, self.depth, self.width, self.height])
                x_new = x_new.permute(0, 4, 1, 5, 2, 6, 3)
                x_new = x_new.reshape([self.num_batch, self.depth, self.width, self.num_points * self.height])
            return z_new, y_new, x_new

        elif self.morph == 1:
            z = torch.linspace(0, 0, 1)
            y = torch.linspace(-int(self.num_points // 2), int(self.num_points // 2), int(self.num_points))
            x = torch.linspace(0, 0, 1)
            z, y, x = torch.meshgrid(z, y, x)
            z_spread = z.reshape(-1, 1)
            y_spread = y.reshape(-1, 1)
            x_spread = x.reshape(-1, 1)

            z_grid = z_spread.repeat([1, self.depth * self.width * self.height])
            z_grid = z_grid.reshape([self.num_points, self.depth, self.width, self.height])
            z_grid = z_grid.unsqueeze(0)  # [N*K,D,W,H]

            y_grid = y_spread.repeat([1, self.depth * self.width * self.height])
            y_grid = y_grid.reshape([self.num_points, self.depth, self.width, self.height])
            y_grid = y_grid.unsqueeze(0)  # [N*K*K*K,D,W,H]

            x_grid = x_spread.repeat([1, self.depth * self.width * self.height])
            x_grid = x_grid.reshape([self.num_points, self.depth, self.width, self.height])
            x_grid = x_grid.unsqueeze(0)  # [N*K*K*K,D,W,H]

            z_new = z_center + z_grid
            y_new = y_center + y_grid
            x_new = x_center + x_grid  # [N*K*K*K,D,W,H]

            z_new = z_new.repeat(self.num_batch, 1, 1, 1, 1)
            y_new = y_new.repeat(self.num_batch, 1, 1, 1, 1)
            x_new = x_new.repeat(self.num_batch, 1, 1, 1, 1)

            z_new = z_new.to(self.device)
            y_new = y_new.to(self.device)
            x_new = x_new.to(self.device)
            x_offset1_new = x_offset1.detach().clone()
            z_offset2_new = z_offset2.detach().clone()

            if if_offset:
                x_offset1_new = x_offset1_new.permute(1, 0, 2, 3, 4)
                z_offset2_new = z_offset2_new.permute(1, 0, 2, 3, 4)
                x_offset1 = x_offset1.permute(1, 0, 2, 3, 4)
                z_offset2 = z_offset2.permute(1, 0, 2, 3, 4)
                center = int(self.num_points // 2)
                x_offset1_new[center] = 0
                z_offset2_new[center] = 0
                for index in range(1, center + 1):
                    x_offset1_new[center + index] = x_offset1_new[center + index - 1] + x_offset1[center + index]
                    x_offset1_new[center - index] = x_offset1_new[center - index + 1] + x_offset1[center - index]
                    z_offset2_new[center + index] = z_offset2_new[center + index - 1] + z_offset2[center + index]
                    z_offset2_new[center - index] = z_offset2_new[center - index + 1] + z_offset2[center - index]
                x_offset1_new = x_offset1_new.permute(1, 0, 2, 3, 4).to(self.device)
                z_offset2_new = z_offset2_new.permute(1, 0, 2, 3, 4).to(self.device)
                z_new = z_new.add(z_offset2_new.mul(self.extend_scope))
                x_new = x_new.add(x_offset1_new.mul(self.extend_scope))
            z_new = z_new.reshape([self.num_batch, 1, self.num_points, 1, self.depth, self.width, self.height])
            z_new = z_new.permute(0, 4, 1, 5, 2, 6, 3)
            z_new = z_new.reshape([self.num_batch, self.depth, self.num_points * self.width, self.height])
            y_new = y_new.reshape([self.num_batch, 1, self.num_points, 1, self.depth, self.width, self.height])
            y_new = y_new.permute(0, 4, 1, 5, 2, 6, 3)
            y_new = y_new.reshape([self.num_batch, self.depth, self.num_points * self.width, self.height])
            x_new = x_new.reshape([self.num_batch, 1, self.num_points, 1, self.depth, self.width, self.height])
            x_new = x_new.permute(0, 4, 1, 5, 2, 6, 3)
            x_new = x_new.reshape([self.num_batch, self.depth, self.num_points * self.width, self.height])
            return z_new, y_new, x_new

        else:
            z = torch.linspace(-int(self.num_points // 2), int(self.num_points // 2), int(self.num_points))
            y = torch.linspace(0, 0, 1)
            x = torch.linspace(0, 0, 1)
            z, y, x = torch.meshgrid(z, y, x)
            z_spread = z.reshape(-1, 1)
            y_spread = y.reshape(-1, 1)
            x_spread = x.reshape(-1, 1)

            z_grid = z_spread.repeat([1, self.depth * self.width * self.height])
            z_grid = z_grid.reshape([self.num_points, self.depth, self.width, self.height])
            z_grid = z_grid.unsqueeze(0)  # [N*K,D,W,H]

            y_grid = y_spread.repeat([1, self.depth * self.width * self.height])
            y_grid = y_grid.reshape([self.num_points, self.depth, self.width, self.height])
            y_grid = y_grid.unsqueeze(0)  # [N*K*K*K,D,W,H]

            x_grid = x_spread.repeat([1, self.depth * self.width * self.height])
            x_grid = x_grid.reshape([self.num_points, self.depth, self.width, self.height])
            x_grid = x_grid.unsqueeze(0)  # [N*K*K*K,D,W,H]

            z_new = z_center + z_grid
            y_new = y_center + y_grid
            x_new = x_center + x_grid  # [N*K*K*K,D,W,H]

            z_new = z_new.repeat(self.num_batch, 1, 1, 1, 1)
            y_new = y_new.repeat(self.num_batch, 1, 1, 1, 1)
            x_new = x_new.repeat(self.num_batch, 1, 1, 1, 1)

            z_new = z_new.to(self.device)
            y_new = y_new.to(self.device)
            x_new = x_new.to(self.device)
            x_offset2_new = x_offset2.detach().clone()
            y_offset2_new = y_offset2.detach().clone()

            if if_offset:
                x_offset2_new = x_offset2_new.permute(1, 0, 2, 3, 4)
                y_offset2_new = y_offset2_new.permute(1, 0, 2, 3, 4)
                x_offset2 = x_offset2.permute(1, 0, 2, 3, 4)
                y_offset2 = y_offset2.permute(1, 0, 2, 3, 4)
                center = int(self.num_points // 2)
                x_offset2_new[center] = 0
                x_offset2_new[center] = 0
                for index in range(1, center + 1):
                    x_offset2_new[center + index] = x_offset2_new[center + index - 1] + x_offset2[center + index]
                    x_offset2_new[center - index] = x_offset2_new[center - index + 1] + x_offset2[center - index]
                    y_offset2_new[center + index] = y_offset2_new[center + index - 1] + y_offset2[center + index]
                    y_offset2_new[center - index] = y_offset2_new[center - index + 1] + y_offset2[center - index]
                x_offset2_new = x_offset2_new.permute(1, 0, 2, 3, 4).to(self.device)
                y_offset2_new = y_offset2_new.permute(1, 0, 2, 3, 4).to(self.device)
                x_new = x_new.add(x_offset2_new.mul(self.extend_scope))
                y_new = y_new.add(y_offset2_new.mul(self.extend_scope))

            z_new = z_new.reshape([self.num_batch, self.num_points, 1, 1, self.depth, self.width, self.height])
            z_new = z_new.permute(0, 4, 1, 5, 2, 6, 3)
            z_new = z_new.reshape([self.num_batch, self.num_points * self.depth, self.width, self.height])

            y_new = y_new.reshape([self.num_batch, self.num_points, 1, 1, self.depth, self.width, self.height])
            y_new = y_new.permute(0, 4, 1, 5, 2, 6, 3)
            y_new = y_new.reshape([self.num_batch, self.num_points * self.depth, self.width, self.height])

            x_new = x_new.reshape([self.num_batch, self.num_points, 1, 1, self.depth, self.width, self.height])
            x_new = x_new.permute(0, 4, 1, 5, 2, 6, 3)
            x_new = x_new.reshape([self.num_batch, self.num_points * self.depth, self.width, self.height])
            return z_new, y_new, x_new

    '''
    input: input feature map [N,C,D,W,H]；coordinate map [N,K*D,K*W,K*H] 
    output: [N,1,K*D,K*W,K*H]  deformed feature map
    '''

    def _bilinear_interpolate_3D(self, input_feature, z, y, x):
        input_feature = input_feature.to(self.device)
        z = z.reshape([-1]).float()
        y = y.reshape([-1]).float()
        x = x.reshape([-1]).float()  # [N*KD*KW*KH]

        zero = torch.zeros([]).int()
        max_z = self.depth - 1
        max_y = self.width - 1
        max_x = self.height - 1

        # find 8 grid locations
        z0 = torch.floor(z).int()
        z1 = z0 + 1
        y0 = torch.floor(y).int()
        y1 = y0 + 1
        x0 = torch.floor(x).int()
        x1 = x0 + 1

        # clip out coordinates exceeding feature map volume以外的点
        z0 = torch.clamp(z0, zero, max_z)
        z1 = torch.clamp(z1, zero, max_z)
        y0 = torch.clamp(y0, zero, max_y)
        y1 = torch.clamp(y1, zero, max_y)
        x0 = torch.clamp(x0, zero, max_x)
        x1 = torch.clamp(x1, zero, max_x)  # [N*KD*KW*KH]

        # convert input_feature and coordinate X, Y to 3D，for gathering
        # input_feature_flat = input_feature.reshape([-1, self.num_channels])   # [N*D*W*H, C]
        input_feature_flat = input_feature.flatten()
        input_feature_flat = input_feature_flat.reshape(self.num_batch, self.num_channels, self.depth, self.width,
                                                        self.height)
        input_feature_flat = input_feature_flat.permute(0, 2, 3, 4, 1)
        input_feature_flat = input_feature_flat.reshape(-1, self.num_channels)
        dimension = self.height * self.width * self.depth

        base = torch.arange(self.num_batch) * dimension
        base = base.reshape([-1, 1]).float()  # [N,1]

        repeat = torch.ones([self.num_points * self.depth * self.width * self.height]).unsqueeze(0)
        repeat = repeat.float()  # [1,D*W*H*K*K*K]

        base = torch.matmul(base, repeat)  # [N,1] * [1,D*W*H*K*K*K]  ==> [N,D*W*H*K*K*K]
        base = base.reshape([-1])  # [D*W*H*K*K*K]

        base = base.to(self.device)

        base_z0 = base + z0 * self.height * self.width
        base_z1 = base + z1 * self.height * self.width
        base_y0 = base + y0 * self.height
        base_y1 = base + y1 * self.height

        # top rectangle of the neighbourhood volume
        index_a0 = base_y0 + base_z0 - base + x0
        index_b0 = base_y0 + base_z1 - base + x0
        index_c0 = base_y0 + base_z0 - base + x1
        index_d0 = base_y0 + base_z1 - base + x1  # [N*KD*KW*KH]

        # bottom rectangle of the neighbourhood volume
        index_a1 = base_y1 + base_z0 - base + x0
        index_b1 = base_y1 + base_z1 - base + x0
        index_c1 = base_y1 + base_z0 - base + x1
        index_d1 = base_y1 + base_z1 - base + x1  # [N*KD*KW*KH]

        # get 8 grid values  ([N*D*W*H,C], [N*D*W*H*27])
        value_a0 = input_feature_flat[index_a0.type(torch.int64)]
        value_b0 = input_feature_flat[index_b0.type(torch.int64)]
        value_c0 = input_feature_flat[index_c0.type(torch.int64)]
        value_d0 = input_feature_flat[index_d0.type(torch.int64)]
        value_a1 = input_feature_flat[index_a1.type(torch.int64)]
        value_b1 = input_feature_flat[index_b1.type(torch.int64)]
        value_c1 = input_feature_flat[index_c1.type(torch.int64)]
        value_d1 = input_feature_flat[index_d1.type(torch.int64)]  # [N*KD*KW*KH, C]

        # find 8 grid locations
        z0 = torch.floor(z).int()
        z1 = z0 + 1
        y0 = torch.floor(y).int()
        y1 = y0 + 1
        x0 = torch.floor(x).int()
        x1 = x0 + 1

        # clip out coordinates exceeding feature map volume以外的点
        z0 = torch.clamp(z0, zero, max_z + 1)
        z1 = torch.clamp(z1, zero, max_z + 1)
        y0 = torch.clamp(y0, zero, max_y + 1)
        y1 = torch.clamp(y1, zero, max_y + 1)
        x0 = torch.clamp(x0, zero, max_x + 1)
        x1 = torch.clamp(x1, zero, max_x + 1)  # [N*KD*KW*KH]

        x0_float = x0.float()
        x1_float = x1.float()
        y0_float = y0.float()
        y1_float = y1.float()
        z0_float = z0.float()
        z1_float = z1.float()

        vol_a0 = ((z1_float - z) * (y1_float - y) * (x1_float - x)).unsqueeze(-1)
        vol_b0 = ((z - z0_float) * (y1_float - y) * (x1_float - x)).unsqueeze(-1)
        vol_c0 = ((z1_float - z) * (y1_float - y) * (x - x0_float)).unsqueeze(-1)
        vol_d0 = ((z - z0_float) * (y1_float - y) * (x - x0_float)).unsqueeze(-1)
        vol_a1 = ((z1_float - z) * (y - y0_float) * (x1_float - x)).unsqueeze(-1)
        vol_b1 = ((z - z0_float) * (y - y0_float) * (x1_float - x)).unsqueeze(-1)
        vol_c1 = ((z1_float - z) * (y - y0_float) * (x - x0_float)).unsqueeze(-1)
        vol_d1 = ((z - z0_float) * (y - y0_float) * (x - x0_float)).unsqueeze(-1)  # [N*KD*KW*KH, C]

        outputs = value_a0 * vol_a0 + value_b0 * vol_b0 + value_c0 * vol_c0 + value_d0 * vol_d0 + value_a1 * vol_a1 + value_b1 * vol_b1 + value_c1 * vol_c1 + value_d1 * vol_d1

        if self.morph == 0:
            outputs = outputs.reshape(
                [self.num_batch, self.depth, self.width, self.num_points * self.height, self.num_channels])
            outputs = outputs.permute(0, 4, 1, 2, 3)
        elif self.morph == 1:
            outputs = outputs.reshape(
                [self.num_batch, self.depth, self.num_points * self.width, self.height, self.num_channels])
            outputs = outputs.permute(0, 4, 1, 2, 3)
        else:
            outputs = outputs.reshape(
                [self.num_batch, self.num_points * self.depth, self.width, self.height, self.num_channels])
            outputs = outputs.permute(0, 4, 1, 2, 3)
        return outputs

    def deform_conv(self, input, offset, if_offset):
        z, y, x = self._coordinate_map_3D(offset, if_offset)
        deformed_feature = self._bilinear_interpolate_3D(input, z, y, x)
        return deformed_feature

    def forward(self, f):
        offset = self.offset_conv(f)
        offset = self.bn(offset)
        offset = torch.tanh(offset)
        input_shape = f.shape

        dcn = DCN(input_shape, self.kernel_size, self.extend_scope, self.morph, self.device)
        deformed_feature = dcn.deform_conv(f, offset, self.if_offset)
        if self.morph == 0:
            x = self.dcn_conv_x(deformed_feature)
            x = self.gn(x)
            x = self.relu(x)
            return x
        elif self.morph == 1:
            x = self.dcn_conv_y(deformed_feature)
            x = self.gn(x)
            x = self.relu(x)
            return x
        else:
            x = self.dcn_conv_z(deformed_feature)
            x = self.gn(x)
            x = self.relu(x)
            return x

class AttnBlock(nn.Module):
    def __init__(self, in_ch = 16 * 3):
        super().__init__()
        self.group_norm = nn.GroupNorm(8, in_ch)
        self.proj_q = nn.Conv3d(in_ch, in_ch // 2, 1, stride=1, padding=0)
        self.proj_k = nn.Conv3d(in_ch, in_ch // 2, 1, stride=1, padding=0)
        self.proj_v = nn.Conv3d(in_ch, in_ch // 2, 1, stride=1, padding=0)
        self.proj = nn.Conv3d(in_ch, in_ch, 1, stride=1, padding=0)
        self.initialize()

    def initialize(self):
        for module in [self.proj_q, self.proj_k, self.proj_v, self.proj]:
            init.xavier_uniform_(module.weight)
            init.zeros_(module.bias)
        init.xavier_uniform_(self.proj.weight, gain=1e-5)

    def forward(self, x):
        B, C, H, W, D = x.shape
        # D = D // 2
        # H = H // 2
        # W = W // 2
        C = C // 2

        h = self.group_norm(x)
        q = self.proj_q(h)
        k = self.proj_k(h)
        v = self.proj_v(h)
        # q = x
        # k = y
        # v = z

        q = q.permute(0, 2, 3, 4, 1).view(B, H * W * D, C)
        k = k.view(B, C, H * W * D)
        w = torch.bmm(q, k) * (int(C) ** (-0.5))
        assert list(w.shape) == [B, H * W * D, H * W * D]
        w = F.softmax(w, dim=-1)

        v = v.permute(0, 2, 3, 4, 1).view(B, H * W * D, C)
        h = torch.bmm(w, v)
        assert list(h.shape) == [B, H * W * D, C]
        h = h.view(B, H, W, D, C).permute(0, 4, 1, 2, 3)
        h = self.proj(h)

        return x + h

class Conv3DSelfAttention(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(Conv3DSelfAttention, self).__init__()

        # 3D卷积层用于计算 query、key 和 value
        self.conv_query = nn.Conv3d(in_channels, out_channels, kernel_size, padding=1)
        self.conv_key = nn.Conv3d(in_channels, out_channels, kernel_size, padding=1)
        self.conv_value = nn.Conv3d(in_channels, out_channels, kernel_size, padding=1)

        # 注意力缩放系数
        self.scale = 1.0 / (out_channels ** 0.5)

    def forward(self, x):
        # 计算 query、key 和 value
        query = self.conv_query(x)
        key = self.conv_key(x)
        value = self.conv_value(x)

        # B, C, H, W, D = q.shape
        # query = x
        # key = y
        # value = z

        # q = q.permute(0, 2, 3, 4, 1).view(B, H * W * D, C)
        # k = k.view(B, C, H * W * D)
        # w = torch.bmm(q, k) * (int(C) ** (-0.5))
        # assert list(w.shape) == [B, H * W * D, H * W * D]
        # w = F.softmax(w, dim=-1)
        #
        # v = v.permute(0, 2, 3, 4, 1).view(B, H * W * D, C)
        # h = torch.bmm(w, v)
        # assert list(h.shape) == [B, H * W * D, C]
        # attended_value = h.view(B, H, W, D, C).permute(0, 4, 1, 2, 3)

        # 计算注意力分数
        attention_scores = torch.matmul(query.view(query.size(0), -1, query.size(-3), query.size(-2), query.size(-1)),
                                       key.view(key.size(0), -1, key.size(-3), key.size(-2), key.size(-1)).permute(0, 1, 4, 3, 2))
        attention_scores = attention_scores * self.scale

        # 执行 softmax 操作获得注意力权重
        attention_weights = nn.functional.softmax(attention_scores, dim=-1)

        # 使用注意力权重加权 value
        attended_value = torch.matmul(attention_weights, value.view(value.size(0), -1, value.size(-3), value.size(-2), value.size(-1)))

        return attended_value + x

class UNETR_Prompt_dualpath(nn.Module):
    """
    UNETR based on: "Hatamizadeh et al.,
    UNETR: Transformers for 3D Medical Image Segmentation <https://arxiv.org/abs/2103.10504>"
    """

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            img_size: Tuple[int, int, int],
            feature_size: int = 16,
            hidden_size: int = 768,
            mlp_dim: int = 3072,
            num_heads: int = 12,
            device: str = "cuda:0",
            pos_embed: str = "perceptron",
            norm_name: Union[Tuple, str] = "instance",
            conv_block: bool = False,
            res_block: bool = True,
            dropout_rate: float = 0.0,
    ) -> None:
        """
        Args:
            in_channels: dimension of input channels.
            out_channels: dimension of output channels.
            img_size: dimension of input image.
            feature_size: dimension of network feature size.
            hidden_size: dimension of hidden layer.
            mlp_dim: dimension of feedforward layer.
            num_heads: number of attention heads.
            pos_embed: position embedding layer type.
            norm_name: feature normalization type and arguments.
            conv_block: bool argument to determine if convolutional block is used.
            res_block: bool argument to determine if residual block is used.
            dropout_rate: faction of the input units to drop.

        Examples::

            # for single channel input 4-channel output with patch size of (96,96,96), feature size of 32 and batch norm
            >>> net = UNETR(in_channels=1, out_channels=4, img_size=(96,96,96), feature_size=32, norm_name='batch')

            # for 4-channel input 3-channel output with patch size of (128,128,128), conv position embedding and instance norm
            >>> net = UNETR(in_channels=4, out_channels=3, img_size=(128,128,128), pos_embed='conv', norm_name='instance')

        """

        super().__init__()

        if not (0 <= dropout_rate <= 1):
            raise AssertionError("dropout_rate should be between 0 and 1.")

        if hidden_size % num_heads != 0:
            raise AssertionError("hidden size should be divisible by num_heads.")

        if pos_embed not in ["conv", "perceptron"]:
            raise KeyError(f"Position embedding layer of type {pos_embed} is not supported.")
        self.device = device
        self.num_layers = 12
        self.patch_size = (16, 16, 16)
        self.feat_size = (
            img_size[0] // self.patch_size[0],
            img_size[1] // self.patch_size[1],
            img_size[2] // self.patch_size[2],
        )
        self.hidden_size = hidden_size
        self.classification = False
        self.vit = ViT(
            in_channels=in_channels,
            img_size=img_size,
            patch_size=self.patch_size,
            hidden_size=hidden_size,
            mlp_dim=mlp_dim,
            num_layers=self.num_layers,
            num_heads=num_heads,
            pos_embed=pos_embed,
            classification=self.classification,
            dropout_rate=dropout_rate,
        )
        self.encoder1 = UnetrBasicBlock(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=feature_size,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.encoder2 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 2,
            num_layer=2,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.encoder3 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 4,
            num_layer=1,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.encoder4 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 8,
            num_layer=0,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.decoder5 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 8,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder5_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 8,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder4 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 8,
            out_channels=feature_size * 4,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder4_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 8,
            out_channels=feature_size * 4,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )



        self.decoder3 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 4,
            out_channels=feature_size * 2,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder3_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 4,
            out_channels=feature_size * 2,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )



        self.decoder2 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 2,
            out_channels=feature_size,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder2_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 2,
            out_channels=feature_size,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )


        self.adapter_out = UnetOutBlock(spatial_dims=3, in_channels=feature_size, out_channels=out_channels)  # type: ignore
        self.adapter_out_airway = UnetOutBlock(spatial_dims=3, in_channels=feature_size,
                                        out_channels=out_channels)  # type: ignore


        self.device = device
        self.adapter_conv00 = EncoderConv(in_ch=1, out_ch=16)
        self.adapter_conv0x = DCN_Conv(in_ch=1, out_ch=16, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True, device=self.device)
        self.adapter_conv0y = DCN_Conv(in_ch=1, out_ch=16, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True, device=self.device)
        self.adapter_conv0z = DCN_Conv(in_ch=1, out_ch=16, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True, device=self.device)
        self.adapter_conv_3d_self_attention_1 = Conv3DSelfAttention(in_channels=16 * 1, out_channels=16 * 1, kernel_size=3)
        self.adapter_conv0xx = MultiScaleConv3D(in_channels=1, out_channels=16)
        self.adapter_conv1 = EncoderConv(4 * 16, 16)

        self.adapter_conv20 = EncoderConv(in_ch=16, out_ch=16 * 1)
        self.adapter_conv2x = DCN_Conv(in_ch=16, out_ch=16 * 1, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True, device=self.device)
        self.adapter_conv2y = DCN_Conv(in_ch=16, out_ch=16 * 1, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True, device=self.device)
        self.adapter_conv2z = DCN_Conv(in_ch=16, out_ch=16 * 1, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True, device=self.device)
        self.adapter_conv_3d_self_attention_2 = Conv3DSelfAttention(in_channels=16 * 2, out_channels=16 * 2, kernel_size=3)
        self.adapter_conv2xx = MultiScaleConv3D(in_channels=16, out_channels=16 * 1)
        self.adapter_conv3 = EncoderConv(4 * 16, 2 * 16)
        #
        self.maxpooling = nn.MaxPool3d(2)
        #
        self.adapter_conv30 = EncoderConv(in_ch=16 * 2, out_ch=16 * 2)
        self.adapter_conv3xx = MultiScaleConv3D(in_channels=16 * 2, out_channels=16 * 4)
        self.adapter_conv3x = DCN_Conv(in_ch=16 * 2, out_ch=16 * 2, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True, device=self.device)
        self.adapter_conv3y = DCN_Conv(in_ch=16 * 2, out_ch=16 * 2, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True, device=self.device)
        self.adapter_conv3z = DCN_Conv(in_ch=16 * 2, out_ch=16 * 2, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True, device=self.device)
        self.adapter_conv4 = EncoderConv(8 * 16, 4 * 16)
        #
        # self.adapter_conv40 = EncoderConv(in_ch=16 * 4, out_ch=16 * 4)
        self.adapter_conv4x = MultiScaleConv3D(in_channels=16 * 4, out_channels=16 * 8)
        self.adapter_a2v_64 = MultiScaleConv3D(in_channels=16 * 4, out_channels=16 * 4)
        self.adapter_a2v_32 = MultiScaleConv3D(in_channels=16 * 2, out_channels=16 * 2)
        self.adapter_a2v_16 = MultiScaleConv3D(in_channels=16 * 1, out_channels=16 * 1)
        # self.adapter_conv5 = EncoderConv(8 * 16, 8 * 16)

        #
        # self.PromptBlock = MultiScaleConv3D(in_channels=1, out_channels=16)

        self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)

        # self.adapter_conv6 = EncoderConv(8 * 16, 8 * 16)
        # self.adapter_conv7 = EncoderConv(8 * 16, 4 * 16)
        # self.adapter_conv8 = EncoderConv(4 * 16, 2 * 16)
        # self.adapter_conv9 = EncoderConv(2 * 16, 1 * 16)
        # self.test = AttnBlock()

        # self.conv_3d_self_attention_1 = Conv3DSelfAttention(in_channels=16 * 1, out_channels=16 * 1, kernel_size=3)
        # self.conv_3d_self_attention_2 = Conv3DSelfAttention(in_channels=16 * 2, out_channels=16 * 2, kernel_size=3)
        # self.conv_3d_self_attention_3 = Conv3DSelfAttention(in_channels=16 * 4, out_channels=16 * 4, kernel_size=3)
    def proj_feat(self, x, hidden_size, feat_size):
        x = x.view(x.size(0), feat_size[0], feat_size[1], feat_size[2], hidden_size)
        x = x.permute(0, 4, 1, 2, 3).contiguous()
        return x

    def load_from(self, weights):
        with torch.no_grad():
            res_weight = weights
            # copy weights from patch embedding
            for i in weights["state_dict"]:
                print(i)
            self.vit.patch_embedding.position_embeddings.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.position_embeddings_3d"]
            )
            self.vit.patch_embedding.cls_token.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.cls_token"]
            )
            self.vit.patch_embedding.patch_embeddings[1].weight.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.patch_embeddings.1.weight"]
            )
            self.vit.patch_embedding.patch_embeddings[1].bias.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.patch_embeddings.1.bias"]
            )

            # copy weights from  encoding blocks (default: num of blocks: 12)
            for bname, block in self.vit.blocks.named_children():
                print(block)
                block.loadFrom(weights, n_block=bname)
            # last norm layer of transformer
            self.vit.norm.weight.copy_(weights["state_dict"]["module.transformer.norm.weight"])
            self.vit.norm.bias.copy_(weights["state_dict"]["module.transformer.norm.bias"])

    def forward(self, x_in):
        # print(x_in)
        # x_in = self.PromptBlock(x_in)


        x, hidden_states_out = self.vit(x_in)


        enc1 = self.encoder1(x_in)
        x2 = hidden_states_out[3]
        enc2 = self.encoder2(self.proj_feat(x2, self.hidden_size, self.feat_size))
        x3 = hidden_states_out[6]
        enc3 = self.encoder3(self.proj_feat(x3, self.hidden_size, self.feat_size))
        x4 = hidden_states_out[9]
        enc4 = self.encoder4(self.proj_feat(x4, self.hidden_size, self.feat_size))

        dec4 = self.proj_feat(x, self.hidden_size, self.feat_size)


        # self.adapter_conv00 = EncoderConv(in_ch=1, out_ch=16)
        # self.adapter_conv0x = DCN_Conv(in_ch=1, out_ch=16, kernel_size=9, extend_scope=1.0, morph=0, if_offset=True,
        #                                device=self.device)
        # self.adapter_conv0y = DCN_Conv(in_ch=1, out_ch=16, kernel_size=9, extend_scope=1.0, morph=1, if_offset=True,
        #                                device=self.device)
        # self.adapter_conv0z = DCN_Conv(in_ch=1, out_ch=16, kernel_size=9, extend_scope=1.0, morph=2, if_offset=True,
        #                                device=self.device)
        # self.conv_3d_self_attention_1 = Conv3DSelfAttention(in_channels=16 * 1, out_channels=16 * 1, kernel_size=3)
        # self.adapter_conv0xx = MultiScaleConv3D(in_channels=1, out_channels=16)
        # self.adapter_conv1 = EncoderConv(4 * 16, 16)

        # x_00_0 = self.adapter_conv00(x_in)
        # x_0x_0 = self.adapter_conv0x(x_in)
        # x_0y_0 = self.adapter_conv0y(x_in)
        # x_0z_0 = self.adapter_conv0z(x_in)
        # x_0_1 = self.adapter_conv1(torch.cat([x_0x_0, x_00_0, x_0y_0, x_0z_0], dim=1))
        # x_0_1 = self.adapter_conv_3d_self_attention_1(x_0_1)

        # print(x_0_1.shape)
        #
        # # test = self.test(torch.cat([x_0x_0, x_0y_0, x_0z_0], dim=1))
        # # test = self.test(x_0x_0, x_0y_0, x_0z_0)
        # # x_0_1 = self.adapter_conv1(torch.cat([x_0x_0, x_0y_0, x_0z_0], dim=1))
        # #
        # x_2 = self.maxpooling(x_0_1)
        # x_20_0 = self.adapter_conv20(x_2)
        # x_2x_0 = self.adapter_conv2x(x_2)
        # x_2y_0 = self.adapter_conv2y(x_2)
        # x_2z_0 = self.adapter_conv2z(x_2)
        # x_1_1 = self.adapter_conv3(torch.cat([x_2x_0, x_20_0, x_2y_0, x_2z_0], dim=1))
        # x_1_1 = self.adapter_conv_3d_self_attention_2(x_1_1)

        #
        # # concat = torch.cat([x_2x_0, x_2y_0, x_2z_0], dim=1)
        # # x_1_1 = self.adapter_conv3(torch.cat([x_2x_0, x_20_0], dim=1))
        #
        # x_3 = self.maxpooling(x_1_1)
        # x_30_0 = self.adapter_conv30(x_3)
        # x_3x_0 = self.adapter_conv3x(x_3)
        # x_3y_0 = self.adapter_conv3y(x_3)
        # x_3z_0 = self.adapter_conv3z(x_3)
        # x_2_1 = self.adapter_conv4(torch.cat([x_3x_0, x_30_0, x_3y_0, x_3z_0], dim=1))
        # x_2_1 = self.conv_3d_self_attention_3(x_2_1)

        # x_4 = self.maxpooling(x_2_1)
        # x_3_1 = self.adapter_conv4x(x_4)
        # x_4x_0 = self.adapter_conv4x(x_4)
        # x_3_1 = self.adapter_conv5(torch.cat([x_40_0, x_4x_0], dim=1))

        # x_4_1 = self.adapter_conv6(x_3_1)
        #
        # x_5_1 = self.up(x_4_1)
        # x_5_1 = self.adapter_conv7(x_5_1)
        #
        # x_6_1 = self.up(x_5_1)
        # x_6_1 = self.adapter_conv8(x_6_1)
        #
        # x_7_1 = self.up(x_6_1)
        # x_7_1 = self.adapter_conv9(x_7_1)

        dec3_airway = self.decoder5_airway(dec4, enc4)  # + x_3_1# + x_4_1 #128,12
        dec2_airway = self.decoder4_airway(dec3_airway, enc3)  # + x_2_1# + x_5_1 #64,24
        dec1_airway = self.decoder3_airway(dec2_airway, enc2)  # + x_1_1# + x_6_1# + x_1_1 # 32,48
        out_airway = self.decoder2_airway(dec1_airway, enc1)  # + x_0_1# + x_7_1# + x_0_1 # 16,96
        logits_airway = self.adapter_out_airway(out_airway)

        dec3 = self.decoder5(dec4, enc4) + dec3_airway# + x_3_1# + x_4_1#128,12
        dec2 = self.decoder4(dec3, enc3) + self.adapter_a2v_64(dec2_airway)# + x_2_1# + x_5_1#64,24
        dec1 = self.decoder3(dec2, enc2) + self.adapter_a2v_32(dec1_airway)# + x_1_1# + x_6_1# + x_1_1#32,48
        out = self.decoder2(dec1, enc1) + self.adapter_a2v_16(out_airway)#+ x_0_1# + x_7_1# + x_0_1#16,96
        logits = self.adapter_out(out)

        # print('1')
        return logits, logits_airway#dualpath
        # return logits  # 第一个版本
        # return logits_airway  # 第一个版本-附加实验-气管
        # return logits  # 第一个版本-附加实验-a/v

class UNETR_Prompt_dualpath_av(nn.Module):
    """
    UNETR based on: "Hatamizadeh et al.,
    UNETR: Transformers for 3D Medical Image Segmentation <https://arxiv.org/abs/2103.10504>"
    """

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            img_size: Tuple[int, int, int],
            feature_size: int = 16,
            hidden_size: int = 768,
            mlp_dim: int = 3072,
            num_heads: int = 12,
            device: str = "cuda:0",
            pos_embed: str = "perceptron",
            norm_name: Union[Tuple, str] = "instance",
            conv_block: bool = False,
            res_block: bool = True,
            dropout_rate: float = 0.0,
    ) -> None:
        """
        Args:
            in_channels: dimension of input channels.
            out_channels: dimension of output channels.
            img_size: dimension of input image.
            feature_size: dimension of network feature size.
            hidden_size: dimension of hidden layer.
            mlp_dim: dimension of feedforward layer.
            num_heads: number of attention heads.
            pos_embed: position embedding layer type.
            norm_name: feature normalization type and arguments.
            conv_block: bool argument to determine if convolutional block is used.
            res_block: bool argument to determine if residual block is used.
            dropout_rate: faction of the input units to drop.

        Examples::

            # for single channel input 4-channel output with patch size of (96,96,96), feature size of 32 and batch norm
            >>> net = UNETR(in_channels=1, out_channels=4, img_size=(96,96,96), feature_size=32, norm_name='batch')

            # for 4-channel input 3-channel output with patch size of (128,128,128), conv position embedding and instance norm
            >>> net = UNETR(in_channels=4, out_channels=3, img_size=(128,128,128), pos_embed='conv', norm_name='instance')

        """

        super().__init__()

        if not (0 <= dropout_rate <= 1):
            raise AssertionError("dropout_rate should be between 0 and 1.")

        if hidden_size % num_heads != 0:
            raise AssertionError("hidden size should be divisible by num_heads.")

        if pos_embed not in ["conv", "perceptron"]:
            raise KeyError(f"Position embedding layer of type {pos_embed} is not supported.")
        self.device = device
        self.num_layers = 12
        self.patch_size = (16, 16, 16)
        self.feat_size = (
            img_size[0] // self.patch_size[0],
            img_size[1] // self.patch_size[1],
            img_size[2] // self.patch_size[2],
        )
        self.hidden_size = hidden_size
        self.classification = False
        self.vit = ViT(
            in_channels=in_channels,
            img_size=img_size,
            patch_size=self.patch_size,
            hidden_size=hidden_size,
            mlp_dim=mlp_dim,
            num_layers=self.num_layers,
            num_heads=num_heads,
            pos_embed=pos_embed,
            classification=self.classification,
            dropout_rate=dropout_rate,
        )
        self.encoder1 = UnetrBasicBlock(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=feature_size,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.encoder2 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 2,
            num_layer=2,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.encoder3 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 4,
            num_layer=1,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.encoder4 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 8,
            num_layer=0,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.decoder5 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 8,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder5_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 8,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder4 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 8,
            out_channels=feature_size * 4,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder4_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 8,
            out_channels=feature_size * 4,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )



        self.decoder3 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 4,
            out_channels=feature_size * 2,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder3_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 4,
            out_channels=feature_size * 2,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )



        self.decoder2 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 2,
            out_channels=feature_size,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder2_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 2,
            out_channels=feature_size,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )


        self.adapter_out = UnetOutBlock(spatial_dims=3, in_channels=feature_size, out_channels=out_channels)  # type: ignore
        self.adapter_out_airway = UnetOutBlock(spatial_dims=3, in_channels=feature_size,
                                        out_channels=out_channels)  # type: ignore


        self.device = device
        self.adapter_conv00 = EncoderConv(in_ch=1, out_ch=16)
        self.adapter_conv0x = DCN_Conv(in_ch=1, out_ch=16, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True, device=self.device)
        self.adapter_conv0y = DCN_Conv(in_ch=1, out_ch=16, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True, device=self.device)
        self.adapter_conv0z = DCN_Conv(in_ch=1, out_ch=16, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True, device=self.device)
        self.adapter_conv_3d_self_attention_1 = Conv3DSelfAttention(in_channels=16 * 1, out_channels=16 * 1, kernel_size=3)
        self.adapter_conv0xx = MultiScaleConv3D(in_channels=1, out_channels=16)
        self.adapter_conv1 = EncoderConv(4 * 16, 16)

        self.adapter_conv20 = EncoderConv(in_ch=16, out_ch=16 * 1)
        self.adapter_conv2x = DCN_Conv(in_ch=16, out_ch=16 * 1, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True, device=self.device)
        self.adapter_conv2y = DCN_Conv(in_ch=16, out_ch=16 * 1, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True, device=self.device)
        self.adapter_conv2z = DCN_Conv(in_ch=16, out_ch=16 * 1, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True, device=self.device)
        self.adapter_conv_3d_self_attention_2 = Conv3DSelfAttention(in_channels=16 * 2, out_channels=16 * 2, kernel_size=3)
        self.adapter_conv2xx = MultiScaleConv3D(in_channels=16, out_channels=16 * 1)
        self.adapter_conv3 = EncoderConv(4 * 16, 2 * 16)
        #
        self.maxpooling = nn.MaxPool3d(2)
        #
        self.adapter_conv30 = EncoderConv(in_ch=16 * 2, out_ch=16 * 2)
        self.adapter_conv3xx = MultiScaleConv3D(in_channels=16 * 2, out_channels=16 * 4)
        self.adapter_conv3x = DCN_Conv(in_ch=16 * 2, out_ch=16 * 2, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True, device=self.device)
        self.adapter_conv3y = DCN_Conv(in_ch=16 * 2, out_ch=16 * 2, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True, device=self.device)
        self.adapter_conv3z = DCN_Conv(in_ch=16 * 2, out_ch=16 * 2, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True, device=self.device)
        self.adapter_conv4 = EncoderConv(8 * 16, 4 * 16)
        #
        # self.adapter_conv40 = EncoderConv(in_ch=16 * 4, out_ch=16 * 4)
        self.adapter_conv4x = MultiScaleConv3D(in_channels=16 * 4, out_channels=16 * 8)
        self.adapter_a2v_64 = MultiScaleConv3D(in_channels=16 * 4, out_channels=16 * 4)
        self.adapter_a2v_32 = MultiScaleConv3D(in_channels=16 * 2, out_channels=16 * 2)
        self.adapter_a2v_16 = MultiScaleConv3D(in_channels=16 * 1, out_channels=16 * 1)
        # self.adapter_conv5 = EncoderConv(8 * 16, 8 * 16)

        #
        # self.PromptBlock = MultiScaleConv3D(in_channels=1, out_channels=16)

        self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)

        # self.adapter_conv6 = EncoderConv(8 * 16, 8 * 16)
        # self.adapter_conv7 = EncoderConv(8 * 16, 4 * 16)
        # self.adapter_conv8 = EncoderConv(4 * 16, 2 * 16)
        # self.adapter_conv9 = EncoderConv(2 * 16, 1 * 16)
        # self.test = AttnBlock()

        # self.conv_3d_self_attention_1 = Conv3DSelfAttention(in_channels=16 * 1, out_channels=16 * 1, kernel_size=3)
        # self.conv_3d_self_attention_2 = Conv3DSelfAttention(in_channels=16 * 2, out_channels=16 * 2, kernel_size=3)
        # self.conv_3d_self_attention_3 = Conv3DSelfAttention(in_channels=16 * 4, out_channels=16 * 4, kernel_size=3)
    def proj_feat(self, x, hidden_size, feat_size):
        x = x.view(x.size(0), feat_size[0], feat_size[1], feat_size[2], hidden_size)
        x = x.permute(0, 4, 1, 2, 3).contiguous()
        return x

    def load_from(self, weights):
        with torch.no_grad():
            res_weight = weights
            # copy weights from patch embedding
            for i in weights["state_dict"]:
                print(i)
            self.vit.patch_embedding.position_embeddings.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.position_embeddings_3d"]
            )
            self.vit.patch_embedding.cls_token.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.cls_token"]
            )
            self.vit.patch_embedding.patch_embeddings[1].weight.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.patch_embeddings.1.weight"]
            )
            self.vit.patch_embedding.patch_embeddings[1].bias.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.patch_embeddings.1.bias"]
            )

            # copy weights from  encoding blocks (default: num of blocks: 12)
            for bname, block in self.vit.blocks.named_children():
                print(block)
                block.loadFrom(weights, n_block=bname)
            # last norm layer of transformer
            self.vit.norm.weight.copy_(weights["state_dict"]["module.transformer.norm.weight"])
            self.vit.norm.bias.copy_(weights["state_dict"]["module.transformer.norm.bias"])

    def forward(self, x_in):
        # print(x_in)
        # x_in = self.PromptBlock(x_in)


        x, hidden_states_out = self.vit(x_in)


        enc1 = self.encoder1(x_in)
        x2 = hidden_states_out[3]
        enc2 = self.encoder2(self.proj_feat(x2, self.hidden_size, self.feat_size))
        x3 = hidden_states_out[6]
        enc3 = self.encoder3(self.proj_feat(x3, self.hidden_size, self.feat_size))
        x4 = hidden_states_out[9]
        enc4 = self.encoder4(self.proj_feat(x4, self.hidden_size, self.feat_size))

        dec4 = self.proj_feat(x, self.hidden_size, self.feat_size)


        # self.adapter_conv00 = EncoderConv(in_ch=1, out_ch=16)
        # self.adapter_conv0x = DCN_Conv(in_ch=1, out_ch=16, kernel_size=9, extend_scope=1.0, morph=0, if_offset=True,
        #                                device=self.device)
        # self.adapter_conv0y = DCN_Conv(in_ch=1, out_ch=16, kernel_size=9, extend_scope=1.0, morph=1, if_offset=True,
        #                                device=self.device)
        # self.adapter_conv0z = DCN_Conv(in_ch=1, out_ch=16, kernel_size=9, extend_scope=1.0, morph=2, if_offset=True,
        #                                device=self.device)
        # self.conv_3d_self_attention_1 = Conv3DSelfAttention(in_channels=16 * 1, out_channels=16 * 1, kernel_size=3)
        # self.adapter_conv0xx = MultiScaleConv3D(in_channels=1, out_channels=16)
        # self.adapter_conv1 = EncoderConv(4 * 16, 16)

        # x_00_0 = self.adapter_conv00(x_in)
        # x_0x_0 = self.adapter_conv0x(x_in)
        # x_0y_0 = self.adapter_conv0y(x_in)
        # x_0z_0 = self.adapter_conv0z(x_in)
        # x_0_1 = self.adapter_conv1(torch.cat([x_0x_0, x_00_0, x_0y_0, x_0z_0], dim=1))
        # x_0_1 = self.adapter_conv_3d_self_attention_1(x_0_1)

        # print(x_0_1.shape)
        #
        # # test = self.test(torch.cat([x_0x_0, x_0y_0, x_0z_0], dim=1))
        # # test = self.test(x_0x_0, x_0y_0, x_0z_0)
        # # x_0_1 = self.adapter_conv1(torch.cat([x_0x_0, x_0y_0, x_0z_0], dim=1))
        # #
        # x_2 = self.maxpooling(x_0_1)
        # x_20_0 = self.adapter_conv20(x_2)
        # x_2x_0 = self.adapter_conv2x(x_2)
        # x_2y_0 = self.adapter_conv2y(x_2)
        # x_2z_0 = self.adapter_conv2z(x_2)
        # x_1_1 = self.adapter_conv3(torch.cat([x_2x_0, x_20_0, x_2y_0, x_2z_0], dim=1))
        # x_1_1 = self.adapter_conv_3d_self_attention_2(x_1_1)

        #
        # # concat = torch.cat([x_2x_0, x_2y_0, x_2z_0], dim=1)
        # # x_1_1 = self.adapter_conv3(torch.cat([x_2x_0, x_20_0], dim=1))
        #
        # x_3 = self.maxpooling(x_1_1)
        # x_30_0 = self.adapter_conv30(x_3)
        # x_3x_0 = self.adapter_conv3x(x_3)
        # x_3y_0 = self.adapter_conv3y(x_3)
        # x_3z_0 = self.adapter_conv3z(x_3)
        # x_2_1 = self.adapter_conv4(torch.cat([x_3x_0, x_30_0, x_3y_0, x_3z_0], dim=1))
        # x_2_1 = self.conv_3d_self_attention_3(x_2_1)

        # x_4 = self.maxpooling(x_2_1)
        # x_3_1 = self.adapter_conv4x(x_4)
        # x_4x_0 = self.adapter_conv4x(x_4)
        # x_3_1 = self.adapter_conv5(torch.cat([x_40_0, x_4x_0], dim=1))

        # x_4_1 = self.adapter_conv6(x_3_1)
        #
        # x_5_1 = self.up(x_4_1)
        # x_5_1 = self.adapter_conv7(x_5_1)
        #
        # x_6_1 = self.up(x_5_1)
        # x_6_1 = self.adapter_conv8(x_6_1)
        #
        # x_7_1 = self.up(x_6_1)
        # x_7_1 = self.adapter_conv9(x_7_1)

        dec3_airway = self.decoder5_airway(dec4, enc4)  # + x_3_1# + x_4_1#128,12
        dec2_airway = self.decoder4_airway(dec3_airway, enc3)  # + x_2_1# + x_5_1#64,24
        dec1_airway = self.decoder3_airway(dec2_airway, enc2)  # + x_1_1# + x_6_1# + x_1_1#32,48
        out_airway = self.decoder2_airway(dec1_airway, enc1)  # + x_0_1# + x_7_1# + x_0_1#16,96
        logits_airway = self.adapter_out_airway(out_airway)

        dec3 = self.decoder5(dec4, enc4) + dec3_airway# + x_3_1# + x_4_1#128,12
        dec2 = self.decoder4(dec3, enc3) + self.adapter_a2v_64(dec2_airway)# + x_2_1# + x_5_1#64,24
        dec1 = self.decoder3(dec2, enc2) + self.adapter_a2v_32(dec1_airway)# + x_1_1# + x_6_1# + x_1_1#32,48
        out = self.decoder2(dec1, enc1) + self.adapter_a2v_16(out_airway)#+ x_0_1# + x_7_1# + x_0_1#16,96
        logits = self.adapter_out(out)

        # print('1')
        # return logits, logits_airway#dualpath
        # return logits  # 第一个版本
        # return logits_airway  # 第一个版本-附加实验-气管
        return logits  # 第一个版本-附加实验-a/v

class UNETR_Prompt_dualpath_adapter(nn.Module):
    """
    UNETR based on: "Hatamizadeh et al.,
    UNETR: Transformers for 3D Medical Image Segmentation <https://arxiv.org/abs/2103.10504>"
    """

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            img_size: Tuple[int, int, int],
            feature_size: int = 16,
            hidden_size: int = 768,
            mlp_dim: int = 3072,
            num_heads: int = 12,
            device: str = "cuda:0",
            pos_embed: str = "perceptron",
            norm_name: Union[Tuple, str] = "instance",
            conv_block: bool = False,
            res_block: bool = True,
            dropout_rate: float = 0.0,
    ) -> None:
        """
        Args:
            in_channels: dimension of input channels.
            out_channels: dimension of output channels.
            img_size: dimension of input image.
            feature_size: dimension of network feature size.
            hidden_size: dimension of hidden layer.
            mlp_dim: dimension of feedforward layer.
            num_heads: number of attention heads.
            pos_embed: position embedding layer type.
            norm_name: feature normalization type and arguments.
            conv_block: bool argument to determine if convolutional block is used.
            res_block: bool argument to determine if residual block is used.
            dropout_rate: faction of the input units to drop.

        Examples::

            # for single channel input 4-channel output with patch size of (96,96,96), feature size of 32 and batch norm
            >>> net = UNETR(in_channels=1, out_channels=4, img_size=(96,96,96), feature_size=32, norm_name='batch')

            # for 4-channel input 3-channel output with patch size of (128,128,128), conv position embedding and instance norm
            >>> net = UNETR(in_channels=4, out_channels=3, img_size=(128,128,128), pos_embed='conv', norm_name='instance')

        """

        super().__init__()

        if not (0 <= dropout_rate <= 1):
            raise AssertionError("dropout_rate should be between 0 and 1.")

        if hidden_size % num_heads != 0:
            raise AssertionError("hidden size should be divisible by num_heads.")

        if pos_embed not in ["conv", "perceptron"]:
            raise KeyError(f"Position embedding layer of type {pos_embed} is not supported.")
        self.device = device
        self.num_layers = 12
        self.patch_size = (16, 16, 16)
        self.feat_size = (
            img_size[0] // self.patch_size[0],
            img_size[1] // self.patch_size[1],
            img_size[2] // self.patch_size[2],
        )
        self.hidden_size = hidden_size
        self.classification = False
        self.vit = ViT(
            in_channels=in_channels,
            img_size=img_size,
            patch_size=self.patch_size,
            hidden_size=hidden_size,
            mlp_dim=mlp_dim,
            num_layers=self.num_layers,
            num_heads=num_heads,
            pos_embed=pos_embed,
            classification=self.classification,
            dropout_rate=dropout_rate,
        )
        self.encoder1 = UnetrBasicBlock(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=feature_size,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.encoder2 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 2,
            num_layer=2,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.encoder3 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 4,
            num_layer=1,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.encoder4 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 8,
            num_layer=0,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.decoder5 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 8,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder5_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 8,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder4 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 8,
            out_channels=feature_size * 4,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder4_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 8,
            out_channels=feature_size * 4,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )



        self.decoder3 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 4,
            out_channels=feature_size * 2,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder3_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 4,
            out_channels=feature_size * 2,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )



        self.decoder2 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 2,
            out_channels=feature_size,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder2_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 2,
            out_channels=feature_size,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )


        self.adapter_out_av = UnetOutBlock(spatial_dims=3, in_channels=feature_size, out_channels=out_channels)  # type: ignore
        self.adapter_out_airway_av = UnetOutBlock(spatial_dims=3, in_channels=feature_size,
                                        out_channels=out_channels)  # type: ignore


        self.device = device
        self.adapter_conv00 = EncoderConv(in_ch=1, out_ch=16)
        self.adapter_conv0x = DCN_Conv(in_ch=1, out_ch=16, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True, device=self.device)
        self.adapter_conv0y = DCN_Conv(in_ch=1, out_ch=16, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True, device=self.device)
        self.adapter_conv0z = DCN_Conv(in_ch=1, out_ch=16, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True, device=self.device)
        self.adapter_conv_3d_self_attention_1 = Conv3DSelfAttention(in_channels=16 * 1, out_channels=16 * 1, kernel_size=3)
        self.adapter_conv0xx = MultiScaleConv3D(in_channels=1, out_channels=16)
        self.adapter_conv1 = EncoderConv(4 * 16, 16)

        self.adapter_conv20 = EncoderConv(in_ch=16, out_ch=16 * 1)
        self.adapter_conv2x = DCN_Conv(in_ch=16, out_ch=16 * 1, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True, device=self.device)
        self.adapter_conv2y = DCN_Conv(in_ch=16, out_ch=16 * 1, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True, device=self.device)
        self.adapter_conv2z = DCN_Conv(in_ch=16, out_ch=16 * 1, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True, device=self.device)
        self.adapter_conv_3d_self_attention_2 = Conv3DSelfAttention(in_channels=16 * 2, out_channels=16 * 2, kernel_size=3)
        self.adapter_conv2xx = MultiScaleConv3D(in_channels=16, out_channels=16 * 1)
        self.adapter_conv3 = EncoderConv(4 * 16, 2 * 16)
        #
        self.maxpooling = nn.MaxPool3d(2)
        #
        self.adapter_conv30 = EncoderConv(in_ch=16 * 2, out_ch=16 * 2)
        self.adapter_conv3xx = MultiScaleConv3D(in_channels=16 * 2, out_channels=16 * 4)
        self.adapter_conv3x = DCN_Conv(in_ch=16 * 2, out_ch=16 * 2, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True, device=self.device)
        self.adapter_conv3y = DCN_Conv(in_ch=16 * 2, out_ch=16 * 2, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True, device=self.device)
        self.adapter_conv3z = DCN_Conv(in_ch=16 * 2, out_ch=16 * 2, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True, device=self.device)
        self.adapter_conv4 = EncoderConv(8 * 16, 4 * 16)
        #
        # self.adapter_conv40 = EncoderConv(in_ch=16 * 4, out_ch=16 * 4)
        self.adapter_conv4x = MultiScaleConv3D(in_channels=16 * 4, out_channels=16 * 8)
        self.adapter_a2v_64 = MultiScaleConv3D(in_channels=16 * 4, out_channels=16 * 4)
        self.adapter_a2v_32 = MultiScaleConv3D(in_channels=16 * 2, out_channels=16 * 2)
        self.adapter_a2v_16 = MultiScaleConv3D(in_channels=16 * 1, out_channels=16 * 1)
        # self.adapter_conv5 = EncoderConv(8 * 16, 8 * 16)

        #
        # self.PromptBlock = MultiScaleConv3D(in_channels=1, out_channels=16)

        self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)

        # self.adapter_conv6 = EncoderConv(8 * 16, 8 * 16)
        # self.adapter_conv7 = EncoderConv(8 * 16, 4 * 16)
        # self.adapter_conv8 = EncoderConv(4 * 16, 2 * 16)
        # self.adapter_conv9 = EncoderConv(2 * 16, 1 * 16)
        # self.test = AttnBlock()

        # self.conv_3d_self_attention_1 = Conv3DSelfAttention(in_channels=16 * 1, out_channels=16 * 1, kernel_size=3)
        # self.conv_3d_self_attention_2 = Conv3DSelfAttention(in_channels=16 * 2, out_channels=16 * 2, kernel_size=3)
        # self.conv_3d_self_attention_3 = Conv3DSelfAttention(in_channels=16 * 4, out_channels=16 * 4, kernel_size=3)
    def proj_feat(self, x, hidden_size, feat_size):
        x = x.view(x.size(0), feat_size[0], feat_size[1], feat_size[2], hidden_size)
        x = x.permute(0, 4, 1, 2, 3).contiguous()
        return x

    def load_from(self, weights):
        with torch.no_grad():
            res_weight = weights
            # copy weights from patch embedding
            for i in weights["state_dict"]:
                print(i)
            self.vit.patch_embedding.position_embeddings.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.position_embeddings_3d"]
            )
            self.vit.patch_embedding.cls_token.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.cls_token"]
            )
            self.vit.patch_embedding.patch_embeddings[1].weight.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.patch_embeddings.1.weight"]
            )
            self.vit.patch_embedding.patch_embeddings[1].bias.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.patch_embeddings.1.bias"]
            )

            # copy weights from  encoding blocks (default: num of blocks: 12)
            for bname, block in self.vit.blocks.named_children():
                print(block)
                block.loadFrom(weights, n_block=bname)
            # last norm layer of transformer
            self.vit.norm.weight.copy_(weights["state_dict"]["module.transformer.norm.weight"])
            self.vit.norm.bias.copy_(weights["state_dict"]["module.transformer.norm.bias"])

    def forward(self, x_in):
        # print(x_in)
        # x_in = self.PromptBlock(x_in)


        x, hidden_states_out = self.vit(x_in)


        enc1 = self.encoder1(x_in)
        x2 = hidden_states_out[3]
        enc2 = self.encoder2(self.proj_feat(x2, self.hidden_size, self.feat_size))
        x3 = hidden_states_out[6]
        enc3 = self.encoder3(self.proj_feat(x3, self.hidden_size, self.feat_size))
        x4 = hidden_states_out[9]
        enc4 = self.encoder4(self.proj_feat(x4, self.hidden_size, self.feat_size))

        dec4 = self.proj_feat(x, self.hidden_size, self.feat_size)


        # self.adapter_conv00 = EncoderConv(in_ch=1, out_ch=16)
        # self.adapter_conv0x = DCN_Conv(in_ch=1, out_ch=16, kernel_size=9, extend_scope=1.0, morph=0, if_offset=True,
        #                                device=self.device)
        # self.adapter_conv0y = DCN_Conv(in_ch=1, out_ch=16, kernel_size=9, extend_scope=1.0, morph=1, if_offset=True,
        #                                device=self.device)
        # self.adapter_conv0z = DCN_Conv(in_ch=1, out_ch=16, kernel_size=9, extend_scope=1.0, morph=2, if_offset=True,
        #                                device=self.device)
        # self.conv_3d_self_attention_1 = Conv3DSelfAttention(in_channels=16 * 1, out_channels=16 * 1, kernel_size=3)
        # self.adapter_conv0xx = MultiScaleConv3D(in_channels=1, out_channels=16)
        # self.adapter_conv1 = EncoderConv(4 * 16, 16)

        # x_00_0 = self.adapter_conv00(x_in)
        # x_0x_0 = self.adapter_conv0x(x_in)
        # x_0y_0 = self.adapter_conv0y(x_in)
        # x_0z_0 = self.adapter_conv0z(x_in)
        # x_0_1 = self.adapter_conv1(torch.cat([x_0x_0, x_00_0, x_0y_0, x_0z_0], dim=1))
        # x_0_1 = self.adapter_conv_3d_self_attention_1(x_0_1)

        # print(x_0_1.shape)
        #
        # # test = self.test(torch.cat([x_0x_0, x_0y_0, x_0z_0], dim=1))
        # # test = self.test(x_0x_0, x_0y_0, x_0z_0)
        # # x_0_1 = self.adapter_conv1(torch.cat([x_0x_0, x_0y_0, x_0z_0], dim=1))
        # #
        # x_2 = self.maxpooling(x_0_1)
        # x_20_0 = self.adapter_conv20(x_2)
        # x_2x_0 = self.adapter_conv2x(x_2)
        # x_2y_0 = self.adapter_conv2y(x_2)
        # x_2z_0 = self.adapter_conv2z(x_2)
        # x_1_1 = self.adapter_conv3(torch.cat([x_2x_0, x_20_0, x_2y_0, x_2z_0], dim=1))
        # x_1_1 = self.adapter_conv_3d_self_attention_2(x_1_1)

        #
        # # concat = torch.cat([x_2x_0, x_2y_0, x_2z_0], dim=1)
        # # x_1_1 = self.adapter_conv3(torch.cat([x_2x_0, x_20_0], dim=1))
        #
        # x_3 = self.maxpooling(x_1_1)
        # x_30_0 = self.adapter_conv30(x_3)
        # x_3x_0 = self.adapter_conv3x(x_3)
        # x_3y_0 = self.adapter_conv3y(x_3)
        # x_3z_0 = self.adapter_conv3z(x_3)
        # x_2_1 = self.adapter_conv4(torch.cat([x_3x_0, x_30_0, x_3y_0, x_3z_0], dim=1))
        # x_2_1 = self.conv_3d_self_attention_3(x_2_1)

        # x_4 = self.maxpooling(x_2_1)
        # x_3_1 = self.adapter_conv4x(x_4)
        # x_4x_0 = self.adapter_conv4x(x_4)
        # x_3_1 = self.adapter_conv5(torch.cat([x_40_0, x_4x_0], dim=1))

        # x_4_1 = self.adapter_conv6(x_3_1)
        #
        # x_5_1 = self.up(x_4_1)
        # x_5_1 = self.adapter_conv7(x_5_1)
        #
        # x_6_1 = self.up(x_5_1)
        # x_6_1 = self.adapter_conv8(x_6_1)
        #
        # x_7_1 = self.up(x_6_1)
        # x_7_1 = self.adapter_conv9(x_7_1)

        # dec3_airway = self.decoder5_airway(dec4, enc4)  # + x_3_1# + x_4_1 #128,12
        # dec2_airway = self.decoder4_airway(dec3_airway, enc3)  # + x_2_1# + x_5_1 #64,24
        # dec1_airway = self.decoder3_airway(dec2_airway, enc2)  # + x_1_1# + x_6_1# + x_1_1 # 32,48
        # out_airway = self.decoder2_airway(dec1_airway, enc1)  # + x_0_1# + x_7_1# + x_0_1 # 16,96
        # logits_airway = self.adapter_out_airway_av(out_airway)

        dec3 = self.decoder5(dec4, enc4)# + dec3_airway# + x_3_1# + x_4_1#128,12
        dec2 = self.decoder4(dec3, enc3)# + self.adapter_a2v_64(dec2_airway)# + x_2_1# + x_5_1#64,24
        dec1 = self.decoder3(dec2, enc2)# + self.adapter_a2v_32(dec1_airway)# + x_1_1# + x_6_1# + x_1_1#32,48
        out = self.decoder2(dec1, enc1)# + self.adapter_a2v_16(out_airway)#+ x_0_1# + x_7_1# + x_0_1#16,96
        logits = self.adapter_out_av(out)

        # print('1')
        # return logits, logits_airway#dualpath
        # return logits  # 第一个版本
        # return logits_airway  # 第一个版本-附加实验-气管
        return logits  # 第一个版本-附加实验-a/v

class UNETR_Prompt_dualpath_adapter_dconv(nn.Module):
    """
    UNETR based on: "Hatamizadeh et al.,
    UNETR: Transformers for 3D Medical Image Segmentation <https://arxiv.org/abs/2103.10504>"
    """

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            img_size: Tuple[int, int, int],
            feature_size: int = 16,
            hidden_size: int = 768,
            mlp_dim: int = 3072,
            num_heads: int = 12,
            device: str = "cuda:0",
            pos_embed: str = "perceptron",
            norm_name: Union[Tuple, str] = "instance",
            conv_block: bool = False,
            res_block: bool = True,
            dropout_rate: float = 0.0,
    ) -> None:
        """
        Args:
            in_channels: dimension of input channels.
            out_channels: dimension of output channels.
            img_size: dimension of input image.
            feature_size: dimension of network feature size.
            hidden_size: dimension of hidden layer.
            mlp_dim: dimension of feedforward layer.
            num_heads: number of attention heads.
            pos_embed: position embedding layer type.
            norm_name: feature normalization type and arguments.
            conv_block: bool argument to determine if convolutional block is used.
            res_block: bool argument to determine if residual block is used.
            dropout_rate: faction of the input units to drop.

        Examples::

            # for single channel input 4-channel output with patch size of (96,96,96), feature size of 32 and batch norm
            >>> net = UNETR(in_channels=1, out_channels=4, img_size=(96,96,96), feature_size=32, norm_name='batch')

            # for 4-channel input 3-channel output with patch size of (128,128,128), conv position embedding and instance norm
            >>> net = UNETR(in_channels=4, out_channels=3, img_size=(128,128,128), pos_embed='conv', norm_name='instance')

        """

        super().__init__()

        if not (0 <= dropout_rate <= 1):
            raise AssertionError("dropout_rate should be between 0 and 1.")

        if hidden_size % num_heads != 0:
            raise AssertionError("hidden size should be divisible by num_heads.")

        if pos_embed not in ["conv", "perceptron"]:
            raise KeyError(f"Position embedding layer of type {pos_embed} is not supported.")
        self.device = device
        self.num_layers = 12
        self.patch_size = (16, 16, 16)
        self.feat_size = (
            img_size[0] // self.patch_size[0],
            img_size[1] // self.patch_size[1],
            img_size[2] // self.patch_size[2],
        )
        self.hidden_size = hidden_size
        self.classification = False
        self.vit = ViT(
            in_channels=in_channels,
            img_size=img_size,
            patch_size=self.patch_size,
            hidden_size=hidden_size,
            mlp_dim=mlp_dim,
            num_layers=self.num_layers,
            num_heads=num_heads,
            pos_embed=pos_embed,
            classification=self.classification,
            dropout_rate=dropout_rate,
        )
        self.encoder1 = UnetrBasicBlock(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=feature_size,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.encoder2 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 2,
            num_layer=2,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.encoder3 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 4,
            num_layer=1,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.encoder4 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 8,
            num_layer=0,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.decoder5 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 8,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder5_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 8,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder4 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 8,
            out_channels=feature_size * 4,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder4_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 8,
            out_channels=feature_size * 4,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )



        self.decoder3 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 4,
            out_channels=feature_size * 2,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder3_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 4,
            out_channels=feature_size * 2,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )



        self.decoder2 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 2,
            out_channels=feature_size,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder2_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 2,
            out_channels=feature_size,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )


        self.adapter_out_av = UnetOutBlock(spatial_dims=3, in_channels=feature_size, out_channels=out_channels)  # type: ignore
        self.adapter_out_airway_av = UnetOutBlock(spatial_dims=3, in_channels=feature_size,
                                        out_channels=out_channels)  # type: ignore


        self.device = device
        self.adapter_conv00 = EncoderConv(in_ch=1, out_ch=8)
        self.adapter_conv0x = DCN_Conv(in_ch=1, out_ch=8, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True, device=self.device)
        self.adapter_conv0y = DCN_Conv(in_ch=1, out_ch=8, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True, device=self.device)
        self.adapter_conv0z = DCN_Conv(in_ch=1, out_ch=8, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True, device=self.device)
        self.adapter_conv_3d_self_attention_1 = Conv3DSelfAttention(in_channels=16 * 1, out_channels=16 * 1, kernel_size=3)
        self.adapter_conv0xx = MultiScaleConv3D(in_channels=1, out_channels=16)
        self.adapter_conv1 = EncoderConv(4 * 8, 16)

        self.adapter_conv20 = EncoderConv(in_ch=16, out_ch=8)
        self.adapter_conv2x = DCN_Conv(in_ch=16, out_ch=8, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True, device=self.device)
        self.adapter_conv2y = DCN_Conv(in_ch=16, out_ch=8, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True, device=self.device)
        self.adapter_conv2z = DCN_Conv(in_ch=16, out_ch=8, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True, device=self.device)
        self.adapter_conv_3d_self_attention_2 = Conv3DSelfAttention(in_channels=16 * 2, out_channels=16 * 2, kernel_size=3)
        self.adapter_conv2xx = MultiScaleConv3D(in_channels=16, out_channels=16 * 2)
        self.adapter_conv3 = EncoderConv(4 * 8, 2 * 16)
        #
        self.maxpooling = nn.MaxPool3d(2)
        #
        self.adapter_conv30 = EncoderConv(in_ch=16 * 2, out_ch=8)
        self.adapter_conv3xx = MultiScaleConv3D(in_channels=16 * 2, out_channels=16 * 4)
        self.adapter_conv3x = DCN_Conv(in_ch=16 * 2, out_ch=8, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True, device=self.device)
        self.adapter_conv3y = DCN_Conv(in_ch=16 * 2, out_ch=8, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True, device=self.device)
        self.adapter_conv3z = DCN_Conv(in_ch=16 * 2, out_ch=8, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True, device=self.device)
        self.adapter_conv4 = EncoderConv(4 * 8, 4 * 16)
        #
        # self.adapter_conv40 = EncoderConv(in_ch=16 * 4, out_ch=16 * 4)
        self.adapter_conv4x = MultiScaleConv3D(in_channels=16 * 4, out_channels=16 * 8)
        self.adapter_a2v_64 = MultiScaleConv3D(in_channels=16 * 4, out_channels=16 * 4)
        self.adapter_a2v_32 = MultiScaleConv3D(in_channels=16 * 2, out_channels=16 * 2)
        self.adapter_a2v_16 = MultiScaleConv3D(in_channels=16 * 1, out_channels=16 * 1)
        # self.adapter_conv5 = EncoderConv(8 * 16, 8 * 16)

        #
        # self.PromptBlock = MultiScaleConv3D(in_channels=1, out_channels=16)

        self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)

        # self.adapter_conv6 = EncoderConv(8 * 16, 8 * 16)
        # self.adapter_conv7 = EncoderConv(8 * 16, 4 * 16)
        # self.adapter_conv8 = EncoderConv(4 * 16, 2 * 16)
        # self.adapter_conv9 = EncoderConv(2 * 16, 1 * 16)
        # self.test = AttnBlock()

        self.adapter_conv_3d_self_attention_1 = Conv3DSelfAttention(in_channels=16 * 1, out_channels=16 * 1, kernel_size=3)
        self.adapter_conv_3d_self_attention_2 = Conv3DSelfAttention(in_channels=16 * 2, out_channels=16 * 2, kernel_size=3)
        self.adapter_conv_3d_self_attention_3 = Conv3DSelfAttention(in_channels=16 * 4, out_channels=16 * 4, kernel_size=3)
    def proj_feat(self, x, hidden_size, feat_size):
        x = x.view(x.size(0), feat_size[0], feat_size[1], feat_size[2], hidden_size)
        x = x.permute(0, 4, 1, 2, 3).contiguous()
        return x

    def load_from(self, weights):
        with torch.no_grad():
            res_weight = weights
            # copy weights from patch embedding
            for i in weights["state_dict"]:
                print(i)
            self.vit.patch_embedding.position_embeddings.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.position_embeddings_3d"]
            )
            self.vit.patch_embedding.cls_token.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.cls_token"]
            )
            self.vit.patch_embedding.patch_embeddings[1].weight.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.patch_embeddings.1.weight"]
            )
            self.vit.patch_embedding.patch_embeddings[1].bias.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.patch_embeddings.1.bias"]
            )

            # copy weights from  encoding blocks (default: num of blocks: 12)
            for bname, block in self.vit.blocks.named_children():
                print(block)
                block.loadFrom(weights, n_block=bname)
            # last norm layer of transformer
            self.vit.norm.weight.copy_(weights["state_dict"]["module.transformer.norm.weight"])
            self.vit.norm.bias.copy_(weights["state_dict"]["module.transformer.norm.bias"])

    def forward(self, x_in):
        # print(x_in)
        # x_in = self.PromptBlock(x_in)


        x, hidden_states_out = self.vit(x_in)


        enc1 = self.encoder1(x_in)
        x2 = hidden_states_out[3]
        enc2 = self.encoder2(self.proj_feat(x2, self.hidden_size, self.feat_size))
        x3 = hidden_states_out[6]
        enc3 = self.encoder3(self.proj_feat(x3, self.hidden_size, self.feat_size))
        x4 = hidden_states_out[9]
        enc4 = self.encoder4(self.proj_feat(x4, self.hidden_size, self.feat_size))

        dec4 = self.proj_feat(x, self.hidden_size, self.feat_size)


        # self.adapter_conv00 = EncoderConv(in_ch=1, out_ch=16)
        # self.adapter_conv0x = DCN_Conv(in_ch=1, out_ch=16, kernel_size=9, extend_scope=1.0, morph=0, if_offset=True,
        #                                device=self.device)
        # self.adapter_conv0y = DCN_Conv(in_ch=1, out_ch=16, kernel_size=9, extend_scope=1.0, morph=1, if_offset=True,
        #                                device=self.device)
        # self.adapter_conv0z = DCN_Conv(in_ch=1, out_ch=16, kernel_size=9, extend_scope=1.0, morph=2, if_offset=True,
        #                                device=self.device)
        # self.conv_3d_self_attention_1 = Conv3DSelfAttention(in_channels=16 * 1, out_channels=16 * 1, kernel_size=3)
        # self.adapter_conv0xx = MultiScaleConv3D(in_channels=1, out_channels=16)
        # self.adapter_conv1 = EncoderConv(4 * 16, 16)

        x_00_0 = self.adapter_conv00(x_in)
        x_0x_0 = self.adapter_conv0x(x_in)
        x_0y_0 = self.adapter_conv0y(x_in)
        x_0z_0 = self.adapter_conv0z(x_in)
        x_0_1 = self.adapter_conv1(torch.cat([x_0x_0, x_00_0, x_0y_0, x_0z_0], dim=1))
        # x_0_1 = self.adapter_conv_3d_self_attention_1(x_0_1)

        # print(x_0_1.shape)
        #
        # # test = self.test(torch.cat([x_0x_0, x_0y_0, x_0z_0], dim=1))
        # # test = self.test(x_0x_0, x_0y_0, x_0z_0)
        # # x_0_1 = self.adapter_conv1(torch.cat([x_0x_0, x_0y_0, x_0z_0], dim=1))
        # #
        x_2 = self.maxpooling(x_0_1)
        # x_20_0 = self.adapter_conv20(x_2)
        # x_2x_0 = self.adapter_conv2x(x_2)
        # x_2y_0 = self.adapter_conv2y(x_2)
        # x_2z_0 = self.adapter_conv2z(x_2)
        # x_1_1 = self.adapter_conv3(torch.cat([x_2x_0, x_20_0, x_2y_0, x_2z_0], dim=1))
        x_1_1 = self.adapter_conv2xx(x_2)
        # x_1_1 = self.adapter_conv_3d_self_attention_2(x_1_1)

        #
        # # concat = torch.cat([x_2x_0, x_2y_0, x_2z_0], dim=1)
        # # x_1_1 = self.adapter_conv3(torch.cat([x_2x_0, x_20_0], dim=1))
        #
        x_3 = self.maxpooling(x_1_1)
        # x_30_0 = self.adapter_conv30(x_3)
        # x_3x_0 = self.adapter_conv3x(x_3)
        # x_3y_0 = self.adapter_conv3y(x_3)
        # x_3z_0 = self.adapter_conv3z(x_3)
        # x_2_1 = self.adapter_conv4(torch.cat([x_3x_0, x_30_0, x_3y_0, x_3z_0], dim=1))
        x_2_1 = self.adapter_conv3xx(x_3)
        # x_2_1 = self.adapter_conv_3d_self_attention_3(x_2_1)

        x_4 = self.maxpooling(x_2_1)
        x_3_1 = self.adapter_conv4x(x_4)
        # x_4x_0 = self.adapter_conv4x(x_4)
        # x_3_1 = self.adapter_conv5(torch.cat([x_40_0, x_4x_0], dim=1))

        # x_4_1 = self.adapter_conv6(x_3_1)
        #
        # x_5_1 = self.up(x_4_1)
        # x_5_1 = self.adapter_conv7(x_5_1)
        #
        # x_6_1 = self.up(x_5_1)
        # x_6_1 = self.adapter_conv8(x_6_1)
        #
        # x_7_1 = self.up(x_6_1)
        # x_7_1 = self.adapter_conv9(x_7_1)

        # dec3_airway = self.decoder5_airway(dec4, enc4)  # + x_3_1# + x_4_1 #128,12
        # dec2_airway = self.decoder4_airway(dec3_airway, enc3)  # + x_2_1# + x_5_1 #64,24
        # dec1_airway = self.decoder3_airway(dec2_airway, enc2)  # + x_1_1# + x_6_1# + x_1_1 # 32,48
        # out_airway = self.decoder2_airway(dec1_airway, enc1)  # + x_0_1# + x_7_1# + x_0_1 # 16,96
        # logits_airway = self.adapter_out_airway_av(out_airway)

        dec3 = self.decoder5(dec4, enc4) + x_3_1# + x_4_1#128,12
        dec2 = self.decoder4(dec3, enc3) + x_2_1# + x_5_1#64,24
        dec1 = self.decoder3(dec2, enc2) + x_1_1# + x_6_1# + x_1_1#32,48
        out = self.decoder2(dec1, enc1)+ x_0_1# + x_7_1# + x_0_1#16,96



        logits = self.adapter_out_av(out)

        # print('1')
        # return logits, logits_airway#dualpath
        # return logits  # 第一个版本
        # return logits_airway  # 第一个版本-附加实验-气管
        return logits  # 第一个版本-附加实验-a/v

class UNETR_Prompt_dualpath_adapter_airway(nn.Module):
    """
    UNETR based on: "Hatamizadeh et al.,
    UNETR: Transformers for 3D Medical Image Segmentation <https://arxiv.org/abs/2103.10504>"
    """

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            img_size: Tuple[int, int, int],
            feature_size: int = 16,
            hidden_size: int = 768,
            mlp_dim: int = 3072,
            num_heads: int = 12,
            device: str = "cuda:0",
            pos_embed: str = "perceptron",
            norm_name: Union[Tuple, str] = "instance",
            conv_block: bool = False,
            res_block: bool = True,
            dropout_rate: float = 0.0,
    ) -> None:
        """
        Args:
            in_channels: dimension of input channels.
            out_channels: dimension of output channels.
            img_size: dimension of input image.
            feature_size: dimension of network feature size.
            hidden_size: dimension of hidden layer.
            mlp_dim: dimension of feedforward layer.
            num_heads: number of attention heads.
            pos_embed: position embedding layer type.
            norm_name: feature normalization type and arguments.
            conv_block: bool argument to determine if convolutional block is used.
            res_block: bool argument to determine if residual block is used.
            dropout_rate: faction of the input units to drop.

        Examples::

            # for single channel input 4-channel output with patch size of (96,96,96), feature size of 32 and batch norm
            >>> net = UNETR(in_channels=1, out_channels=4, img_size=(96,96,96), feature_size=32, norm_name='batch')

            # for 4-channel input 3-channel output with patch size of (128,128,128), conv position embedding and instance norm
            >>> net = UNETR(in_channels=4, out_channels=3, img_size=(128,128,128), pos_embed='conv', norm_name='instance')

        """

        super().__init__()

        if not (0 <= dropout_rate <= 1):
            raise AssertionError("dropout_rate should be between 0 and 1.")

        if hidden_size % num_heads != 0:
            raise AssertionError("hidden size should be divisible by num_heads.")

        if pos_embed not in ["conv", "perceptron"]:
            raise KeyError(f"Position embedding layer of type {pos_embed} is not supported.")
        self.device = device
        self.num_layers = 12
        self.patch_size = (16, 16, 16)
        self.feat_size = (
            img_size[0] // self.patch_size[0],
            img_size[1] // self.patch_size[1],
            img_size[2] // self.patch_size[2],
        )
        self.hidden_size = hidden_size
        self.classification = False
        self.vit = ViT(
            in_channels=in_channels,
            img_size=img_size,
            patch_size=self.patch_size,
            hidden_size=hidden_size,
            mlp_dim=mlp_dim,
            num_layers=self.num_layers,
            num_heads=num_heads,
            pos_embed=pos_embed,
            classification=self.classification,
            dropout_rate=dropout_rate,
        )
        self.encoder1 = UnetrBasicBlock(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=feature_size,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.encoder2 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 2,
            num_layer=2,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.encoder3 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 4,
            num_layer=1,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.encoder4 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 8,
            num_layer=0,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.decoder5 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 8,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder5_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 8,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder4 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 8,
            out_channels=feature_size * 4,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder4_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 8,
            out_channels=feature_size * 4,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )



        self.decoder3 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 4,
            out_channels=feature_size * 2,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder3_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 4,
            out_channels=feature_size * 2,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )



        self.decoder2 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 2,
            out_channels=feature_size,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder2_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 2,
            out_channels=feature_size,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )


        self.adapter_out_av = UnetOutBlock(spatial_dims=3, in_channels=feature_size, out_channels=out_channels)  # type: ignore
        self.adapter_out_airway_av = UnetOutBlock(spatial_dims=3, in_channels=feature_size,
                                        out_channels=out_channels)  # type: ignore


        self.device = device
        self.adapter_conv00 = EncoderConv(in_ch=1, out_ch=8)
        self.adapter_conv0x = DCN_Conv(in_ch=1, out_ch=8, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True, device=self.device)
        self.adapter_conv0y = DCN_Conv(in_ch=1, out_ch=8, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True, device=self.device)
        self.adapter_conv0z = DCN_Conv(in_ch=1, out_ch=8, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True, device=self.device)
        self.adapter_conv_3d_self_attention_1 = Conv3DSelfAttention(in_channels=16 * 1, out_channels=16 * 1, kernel_size=3)
        self.adapter_conv0xx = MultiScaleConv3D(in_channels=1, out_channels=16)
        self.adapter_conv1 = EncoderConv(4 * 8, 16)

        self.adapter_conv20 = EncoderConv(in_ch=16, out_ch=8)
        self.adapter_conv2x = DCN_Conv(in_ch=16, out_ch=8, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True, device=self.device)
        self.adapter_conv2y = DCN_Conv(in_ch=16, out_ch=8, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True, device=self.device)
        self.adapter_conv2z = DCN_Conv(in_ch=16, out_ch=8, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True, device=self.device)
        self.adapter_conv_3d_self_attention_2 = Conv3DSelfAttention(in_channels=16 * 2, out_channels=16 * 2, kernel_size=3)
        self.adapter_conv2xx = MultiScaleConv3D(in_channels=16, out_channels=16 * 2)
        self.adapter_conv3 = EncoderConv(4 * 8, 2 * 16)
        #
        self.maxpooling = nn.MaxPool3d(2)
        #
        self.adapter_conv30 = EncoderConv(in_ch=16 * 2, out_ch=8)
        self.adapter_conv3xx = MultiScaleConv3D(in_channels=16 * 2, out_channels=16 * 4)
        self.adapter_conv3x = DCN_Conv(in_ch=16 * 2, out_ch=8, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True, device=self.device)
        self.adapter_conv3y = DCN_Conv(in_ch=16 * 2, out_ch=8, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True, device=self.device)
        self.adapter_conv3z = DCN_Conv(in_ch=16 * 2, out_ch=8, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True, device=self.device)
        self.adapter_conv4 = EncoderConv(4 * 8, 4 * 16)
        #
        # self.adapter_conv40 = EncoderConv(in_ch=16 * 4, out_ch=16 * 4)
        self.adapter_conv4x = MultiScaleConv3D(in_channels=16 * 4, out_channels=16 * 8)
        self.adapter_a2v_64 = MultiScaleConv3D(in_channels=16 * 4, out_channels=16 * 4)
        self.adapter_a2v_32 = MultiScaleConv3D(in_channels=16 * 2, out_channels=16 * 2)
        self.adapter_a2v_16 = MultiScaleConv3D(in_channels=16 * 1, out_channels=16 * 1)
        # self.adapter_conv5 = EncoderConv(8 * 16, 8 * 16)

        #
        # self.PromptBlock = MultiScaleConv3D(in_channels=1, out_channels=16)

        self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)

        # self.adapter_conv6 = EncoderConv(8 * 16, 8 * 16)
        # self.adapter_conv7 = EncoderConv(8 * 16, 4 * 16)
        # self.adapter_conv8 = EncoderConv(4 * 16, 2 * 16)
        # self.adapter_conv9 = EncoderConv(2 * 16, 1 * 16)
        # self.test = AttnBlock()

        self.adapter_conv_3d_self_attention_1 = Conv3DSelfAttention(in_channels=16 * 1, out_channels=16 * 1, kernel_size=3)
        self.adapter_conv_3d_self_attention_2 = Conv3DSelfAttention(in_channels=16 * 2, out_channels=16 * 2, kernel_size=3)
        self.adapter_conv_3d_self_attention_3 = Conv3DSelfAttention(in_channels=16 * 4, out_channels=16 * 4, kernel_size=3)
    def proj_feat(self, x, hidden_size, feat_size):
        x = x.view(x.size(0), feat_size[0], feat_size[1], feat_size[2], hidden_size)
        x = x.permute(0, 4, 1, 2, 3).contiguous()
        return x

    def load_from(self, weights):
        with torch.no_grad():
            res_weight = weights
            # copy weights from patch embedding
            for i in weights["state_dict"]:
                print(i)
            self.vit.patch_embedding.position_embeddings.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.position_embeddings_3d"]
            )
            self.vit.patch_embedding.cls_token.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.cls_token"]
            )
            self.vit.patch_embedding.patch_embeddings[1].weight.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.patch_embeddings.1.weight"]
            )
            self.vit.patch_embedding.patch_embeddings[1].bias.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.patch_embeddings.1.bias"]
            )

            # copy weights from  encoding blocks (default: num of blocks: 12)
            for bname, block in self.vit.blocks.named_children():
                print(block)
                block.loadFrom(weights, n_block=bname)
            # last norm layer of transformer
            self.vit.norm.weight.copy_(weights["state_dict"]["module.transformer.norm.weight"])
            self.vit.norm.bias.copy_(weights["state_dict"]["module.transformer.norm.bias"])

    def forward(self, x_in):
        # print(x_in)
        # x_in = self.PromptBlock(x_in)


        x, hidden_states_out = self.vit(x_in)


        enc1 = self.encoder1(x_in)
        x2 = hidden_states_out[3]
        enc2 = self.encoder2(self.proj_feat(x2, self.hidden_size, self.feat_size))
        x3 = hidden_states_out[6]
        enc3 = self.encoder3(self.proj_feat(x3, self.hidden_size, self.feat_size))
        x4 = hidden_states_out[9]
        enc4 = self.encoder4(self.proj_feat(x4, self.hidden_size, self.feat_size))

        dec4 = self.proj_feat(x, self.hidden_size, self.feat_size)


        # self.adapter_conv00 = EncoderConv(in_ch=1, out_ch=16)
        # self.adapter_conv0x = DCN_Conv(in_ch=1, out_ch=16, kernel_size=9, extend_scope=1.0, morph=0, if_offset=True,
        #                                device=self.device)
        # self.adapter_conv0y = DCN_Conv(in_ch=1, out_ch=16, kernel_size=9, extend_scope=1.0, morph=1, if_offset=True,
        #                                device=self.device)
        # self.adapter_conv0z = DCN_Conv(in_ch=1, out_ch=16, kernel_size=9, extend_scope=1.0, morph=2, if_offset=True,
        #                                device=self.device)
        # self.conv_3d_self_attention_1 = Conv3DSelfAttention(in_channels=16 * 1, out_channels=16 * 1, kernel_size=3)
        # self.adapter_conv0xx = MultiScaleConv3D(in_channels=1, out_channels=16)
        # self.adapter_conv1 = EncoderConv(4 * 16, 16)

        # x_00_0 = self.adapter_conv00(x_in)
        # x_0x_0 = self.adapter_conv0x(x_in)
        # x_0y_0 = self.adapter_conv0y(x_in)
        # x_0z_0 = self.adapter_conv0z(x_in)
        # x_0_1 = self.adapter_conv1(torch.cat([x_0x_0, x_00_0, x_0y_0, x_0z_0], dim=1))
        # x_0_1 = self.adapter_conv_3d_self_attention_1(x_0_1)

        # print(x_0_1.shape)
        #
        # # test = self.test(torch.cat([x_0x_0, x_0y_0, x_0z_0], dim=1))
        # # test = self.test(x_0x_0, x_0y_0, x_0z_0)
        # # x_0_1 = self.adapter_conv1(torch.cat([x_0x_0, x_0y_0, x_0z_0], dim=1))
        # #
        # x_2 = self.maxpooling(x_0_1)
        # x_20_0 = self.adapter_conv20(x_2)
        # x_2x_0 = self.adapter_conv2x(x_2)
        # x_2y_0 = self.adapter_conv2y(x_2)
        # x_2z_0 = self.adapter_conv2z(x_2)
        # x_1_1 = self.adapter_conv3(torch.cat([x_2x_0, x_20_0, x_2y_0, x_2z_0], dim=1))
        # x_1_1 = self.adapter_conv2xx(x_2)
        # x_1_1 = self.adapter_conv_3d_self_attention_2(x_1_1)

        #
        # # concat = torch.cat([x_2x_0, x_2y_0, x_2z_0], dim=1)
        # # x_1_1 = self.adapter_conv3(torch.cat([x_2x_0, x_20_0], dim=1))
        #
        # x_3 = self.maxpooling(x_1_1)
        # x_30_0 = self.adapter_conv30(x_3)
        # x_3x_0 = self.adapter_conv3x(x_3)
        # x_3y_0 = self.adapter_conv3y(x_3)
        # x_3z_0 = self.adapter_conv3z(x_3)
        # x_2_1 = self.adapter_conv4(torch.cat([x_3x_0, x_30_0, x_3y_0, x_3z_0], dim=1))
        # x_2_1 = self.adapter_conv3xx(x_3)
        # x_2_1 = self.adapter_conv_3d_self_attention_3(x_2_1)

        # x_4 = self.maxpooling(x_2_1)
        # x_3_1 = self.adapter_conv4x(x_4)
        # x_4x_0 = self.adapter_conv4x(x_4)
        # x_3_1 = self.adapter_conv5(torch.cat([x_40_0, x_4x_0], dim=1))

        # x_4_1 = self.adapter_conv6(x_3_1)
        #
        # x_5_1 = self.up(x_4_1)
        # x_5_1 = self.adapter_conv7(x_5_1)
        #
        # x_6_1 = self.up(x_5_1)
        # x_6_1 = self.adapter_conv8(x_6_1)
        #
        # x_7_1 = self.up(x_6_1)
        # x_7_1 = self.adapter_conv9(x_7_1)

        dec3_airway = self.decoder5_airway(dec4, enc4)  # + x_3_1# + x_4_1 #128,12
        dec2_airway = self.decoder4_airway(dec3_airway, enc3)  # + x_2_1# + x_5_1 #64,24
        dec1_airway = self.decoder3_airway(dec2_airway, enc2)  # + x_1_1# + x_6_1# + x_1_1 # 32,48
        out_airway = self.decoder2_airway(dec1_airway, enc1)  # + x_0_1# + x_7_1# + x_0_1 # 16,96
        logits_airway = self.adapter_out_airway_av(out_airway)

        dec3 = self.decoder5(dec4, enc4) + dec3_airway# + x_3_1# + x_4_1#128,12
        dec2 = self.decoder4(dec3, enc3) + self.adapter_a2v_64(dec2_airway)# + x_2_1# + x_5_1#64,24
        dec1 = self.decoder3(dec2, enc2) + self.adapter_a2v_32(dec1_airway)# + x_1_1# + x_6_1# + x_1_1#32,48
        out = self.decoder2(dec1, enc1) + self.adapter_a2v_16(out_airway)#+ x_0_1# + x_7_1# + x_0_1#16,96



        logits = self.adapter_out_av(out)

        # print('1')
        return logits, logits_airway#dualpath
        # return logits  # 第一个版本
        # return logits_airway  # 第一个版本-附加实验-气管
        # return logits  # 第一个版本-附加实验-a/v

class UNETR_Prompt_dualpath_dconv_airway(nn.Module):
    """
    UNETR based on: "Hatamizadeh et al.,
    UNETR: Transformers for 3D Medical Image Segmentation <https://arxiv.org/abs/2103.10504>"
    """

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            img_size: Tuple[int, int, int],
            feature_size: int = 16,
            hidden_size: int = 768,
            mlp_dim: int = 3072,
            num_heads: int = 12,
            device: str = "cuda:0",
            pos_embed: str = "perceptron",
            norm_name: Union[Tuple, str] = "instance",
            conv_block: bool = False,
            res_block: bool = True,
            dropout_rate: float = 0.0,
    ) -> None:
        """
        Args:
            in_channels: dimension of input channels.
            out_channels: dimension of output channels.
            img_size: dimension of input image.
            feature_size: dimension of network feature size.
            hidden_size: dimension of hidden layer.
            mlp_dim: dimension of feedforward layer.
            num_heads: number of attention heads.
            pos_embed: position embedding layer type.
            norm_name: feature normalization type and arguments.
            conv_block: bool argument to determine if convolutional block is used.
            res_block: bool argument to determine if residual block is used.
            dropout_rate: faction of the input units to drop.

        Examples::

            # for single channel input 4-channel output with patch size of (96,96,96), feature size of 32 and batch norm
            >>> net = UNETR(in_channels=1, out_channels=4, img_size=(96,96,96), feature_size=32, norm_name='batch')

            # for 4-channel input 3-channel output with patch size of (128,128,128), conv position embedding and instance norm
            >>> net = UNETR(in_channels=4, out_channels=3, img_size=(128,128,128), pos_embed='conv', norm_name='instance')

        """

        super().__init__()

        if not (0 <= dropout_rate <= 1):
            raise AssertionError("dropout_rate should be between 0 and 1.")

        if hidden_size % num_heads != 0:
            raise AssertionError("hidden size should be divisible by num_heads.")

        if pos_embed not in ["conv", "perceptron"]:
            raise KeyError(f"Position embedding layer of type {pos_embed} is not supported.")
        self.device = device
        self.num_layers = 12
        self.patch_size = (16, 16, 16)
        self.feat_size = (
            img_size[0] // self.patch_size[0],
            img_size[1] // self.patch_size[1],
            img_size[2] // self.patch_size[2],
        )
        self.hidden_size = hidden_size
        self.classification = False
        self.vit = ViT(
            in_channels=in_channels,
            img_size=img_size,
            patch_size=self.patch_size,
            hidden_size=hidden_size,
            mlp_dim=mlp_dim,
            num_layers=self.num_layers,
            num_heads=num_heads,
            pos_embed=pos_embed,
            classification=self.classification,
            dropout_rate=dropout_rate,
        )
        self.encoder1 = UnetrBasicBlock(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=feature_size,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.encoder2 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 2,
            num_layer=2,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.encoder3 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 4,
            num_layer=1,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.encoder4 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 8,
            num_layer=0,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.decoder5 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 8,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder5_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 8,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder4 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 8,
            out_channels=feature_size * 4,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder4_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 8,
            out_channels=feature_size * 4,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )



        self.decoder3 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 4,
            out_channels=feature_size * 2,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder3_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 4,
            out_channels=feature_size * 2,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )



        self.decoder2 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 2,
            out_channels=feature_size,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder2_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 2,
            out_channels=feature_size,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )


        self.adapter_out_av = UnetOutBlock(spatial_dims=3, in_channels=feature_size, out_channels=out_channels)  # type: ignore
        self.adapter_out_airway_av = UnetOutBlock(spatial_dims=3, in_channels=feature_size,
                                        out_channels=out_channels)  # type: ignore


        self.device = device
        self.adapter_conv00 = EncoderConv(in_ch=1, out_ch=8)
        self.adapter_conv0x = DCN_Conv(in_ch=1, out_ch=8, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True, device=self.device)
        self.adapter_conv0y = DCN_Conv(in_ch=1, out_ch=8, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True, device=self.device)
        self.adapter_conv0z = DCN_Conv(in_ch=1, out_ch=8, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True, device=self.device)
        self.adapter_conv_3d_self_attention_1 = Conv3DSelfAttention(in_channels=16 * 1, out_channels=16 * 1, kernel_size=3)
        self.adapter_conv0xx = MultiScaleConv3D(in_channels=1, out_channels=16)
        self.adapter_conv1 = EncoderConv(4 * 8, 16)

        self.adapter_conv20 = EncoderConv(in_ch=16, out_ch=8)
        self.adapter_conv2x = DCN_Conv(in_ch=16, out_ch=8, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True, device=self.device)
        self.adapter_conv2y = DCN_Conv(in_ch=16, out_ch=8, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True, device=self.device)
        self.adapter_conv2z = DCN_Conv(in_ch=16, out_ch=8, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True, device=self.device)
        self.adapter_conv_3d_self_attention_2 = Conv3DSelfAttention(in_channels=16 * 2, out_channels=16 * 2, kernel_size=3)
        self.adapter_conv2xx = MultiScaleConv3D(in_channels=16, out_channels=16 * 2)
        self.adapter_conv3 = EncoderConv(4 * 8, 2 * 16)
        #
        self.maxpooling = nn.MaxPool3d(2)
        #
        self.adapter_conv30 = EncoderConv(in_ch=16 * 2, out_ch=8)
        self.adapter_conv3xx = MultiScaleConv3D(in_channels=16 * 2, out_channels=16 * 4)
        self.adapter_conv3x = DCN_Conv(in_ch=16 * 2, out_ch=8, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True, device=self.device)
        self.adapter_conv3y = DCN_Conv(in_ch=16 * 2, out_ch=8, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True, device=self.device)
        self.adapter_conv3z = DCN_Conv(in_ch=16 * 2, out_ch=8, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True, device=self.device)
        self.adapter_conv4 = EncoderConv(4 * 8, 4 * 16)
        #
        # self.adapter_conv40 = EncoderConv(in_ch=16 * 4, out_ch=16 * 4)
        self.adapter_conv4x = MultiScaleConv3D(in_channels=16 * 4, out_channels=16 * 8)
        self.adapter_a2v_64 = MultiScaleConv3D(in_channels=16 * 4, out_channels=16 * 4)
        self.adapter_a2v_32 = MultiScaleConv3D(in_channels=16 * 2, out_channels=16 * 2)
        self.adapter_a2v_16 = MultiScaleConv3D(in_channels=16 * 1, out_channels=16 * 1)
        # self.adapter_conv5 = EncoderConv(8 * 16, 8 * 16)

        #
        # self.PromptBlock = MultiScaleConv3D(in_channels=1, out_channels=16)

        self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)

        # self.adapter_conv6 = EncoderConv(8 * 16, 8 * 16)
        # self.adapter_conv7 = EncoderConv(8 * 16, 4 * 16)
        # self.adapter_conv8 = EncoderConv(4 * 16, 2 * 16)
        # self.adapter_conv9 = EncoderConv(2 * 16, 1 * 16)
        # self.test = AttnBlock()

        self.adapter_conv_3d_self_attention_1 = Conv3DSelfAttention(in_channels=16 * 1, out_channels=16 * 1, kernel_size=3)
        self.adapter_conv_3d_self_attention_2 = Conv3DSelfAttention(in_channels=16 * 2, out_channels=16 * 2, kernel_size=3)
        self.adapter_conv_3d_self_attention_3 = Conv3DSelfAttention(in_channels=16 * 4, out_channels=16 * 4, kernel_size=3)
    def proj_feat(self, x, hidden_size, feat_size):
        x = x.view(x.size(0), feat_size[0], feat_size[1], feat_size[2], hidden_size)
        x = x.permute(0, 4, 1, 2, 3).contiguous()
        return x

    def load_from(self, weights):
        with torch.no_grad():
            res_weight = weights
            # copy weights from patch embedding
            for i in weights["state_dict"]:
                print(i)
            self.vit.patch_embedding.position_embeddings.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.position_embeddings_3d"]
            )
            self.vit.patch_embedding.cls_token.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.cls_token"]
            )
            self.vit.patch_embedding.patch_embeddings[1].weight.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.patch_embeddings.1.weight"]
            )
            self.vit.patch_embedding.patch_embeddings[1].bias.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.patch_embeddings.1.bias"]
            )

            # copy weights from  encoding blocks (default: num of blocks: 12)
            for bname, block in self.vit.blocks.named_children():
                print(block)
                block.loadFrom(weights, n_block=bname)
            # last norm layer of transformer
            self.vit.norm.weight.copy_(weights["state_dict"]["module.transformer.norm.weight"])
            self.vit.norm.bias.copy_(weights["state_dict"]["module.transformer.norm.bias"])

    def forward(self, x_in):
        # print(x_in)
        # x_in = self.PromptBlock(x_in)


        x, hidden_states_out = self.vit(x_in)


        enc1 = self.encoder1(x_in)
        x2 = hidden_states_out[3]
        enc2 = self.encoder2(self.proj_feat(x2, self.hidden_size, self.feat_size))
        x3 = hidden_states_out[6]
        enc3 = self.encoder3(self.proj_feat(x3, self.hidden_size, self.feat_size))
        x4 = hidden_states_out[9]
        enc4 = self.encoder4(self.proj_feat(x4, self.hidden_size, self.feat_size))

        dec4 = self.proj_feat(x, self.hidden_size, self.feat_size)


        # self.adapter_conv00 = EncoderConv(in_ch=1, out_ch=16)
        # self.adapter_conv0x = DCN_Conv(in_ch=1, out_ch=16, kernel_size=9, extend_scope=1.0, morph=0, if_offset=True,
        #                                device=self.device)
        # self.adapter_conv0y = DCN_Conv(in_ch=1, out_ch=16, kernel_size=9, extend_scope=1.0, morph=1, if_offset=True,
        #                                device=self.device)
        # self.adapter_conv0z = DCN_Conv(in_ch=1, out_ch=16, kernel_size=9, extend_scope=1.0, morph=2, if_offset=True,
        #                                device=self.device)
        # self.conv_3d_self_attention_1 = Conv3DSelfAttention(in_channels=16 * 1, out_channels=16 * 1, kernel_size=3)
        # self.adapter_conv0xx = MultiScaleConv3D(in_channels=1, out_channels=16)
        # self.adapter_conv1 = EncoderConv(4 * 16, 16)

        x_00_0 = self.adapter_conv00(x_in)
        x_0x_0 = self.adapter_conv0x(x_in)
        x_0y_0 = self.adapter_conv0y(x_in)
        x_0z_0 = self.adapter_conv0z(x_in)
        x_0_1 = self.adapter_conv1(torch.cat([x_0x_0, x_00_0, x_0y_0, x_0z_0], dim=1))
        # x_0_1 = self.adapter_conv_3d_self_attention_1(x_0_1)

        # print(x_0_1.shape)
        #
        # # test = self.test(torch.cat([x_0x_0, x_0y_0, x_0z_0], dim=1))
        # # test = self.test(x_0x_0, x_0y_0, x_0z_0)
        # # x_0_1 = self.adapter_conv1(torch.cat([x_0x_0, x_0y_0, x_0z_0], dim=1))
        # #
        x_2 = self.maxpooling(x_0_1)
        # x_20_0 = self.adapter_conv20(x_2)
        # x_2x_0 = self.adapter_conv2x(x_2)
        # x_2y_0 = self.adapter_conv2y(x_2)
        # x_2z_0 = self.adapter_conv2z(x_2)
        # x_1_1 = self.adapter_conv3(torch.cat([x_2x_0, x_20_0, x_2y_0, x_2z_0], dim=1))
        x_1_1 = self.adapter_conv2xx(x_2)
        # x_1_1 = self.adapter_conv_3d_self_attention_2(x_1_1)

        #
        # # concat = torch.cat([x_2x_0, x_2y_0, x_2z_0], dim=1)
        # # x_1_1 = self.adapter_conv3(torch.cat([x_2x_0, x_20_0], dim=1))
        #
        x_3 = self.maxpooling(x_1_1)
        # x_30_0 = self.adapter_conv30(x_3)
        # x_3x_0 = self.adapter_conv3x(x_3)
        # x_3y_0 = self.adapter_conv3y(x_3)
        # x_3z_0 = self.adapter_conv3z(x_3)
        # x_2_1 = self.adapter_conv4(torch.cat([x_3x_0, x_30_0, x_3y_0, x_3z_0], dim=1))
        x_2_1 = self.adapter_conv3xx(x_3)
        # x_2_1 = self.adapter_conv_3d_self_attention_3(x_2_1)

        x_4 = self.maxpooling(x_2_1)
        x_3_1 = self.adapter_conv4x(x_4)
        # x_4x_0 = self.adapter_conv4x(x_4)
        # x_3_1 = self.adapter_conv5(torch.cat([x_40_0, x_4x_0], dim=1))

        # x_4_1 = self.adapter_conv6(x_3_1)
        #
        # x_5_1 = self.up(x_4_1)
        # x_5_1 = self.adapter_conv7(x_5_1)
        #
        # x_6_1 = self.up(x_5_1)
        # x_6_1 = self.adapter_conv8(x_6_1)
        #
        # x_7_1 = self.up(x_6_1)
        # x_7_1 = self.adapter_conv9(x_7_1)

        dec3_airway = self.decoder5_airway(dec4, enc4)  # + x_3_1# + x_4_1 #128,12
        dec2_airway = self.decoder4_airway(dec3_airway, enc3)  # + x_2_1# + x_5_1 #64,24
        dec1_airway = self.decoder3_airway(dec2_airway, enc2)  # + x_1_1# + x_6_1# + x_1_1 # 32,48
        out_airway = self.decoder2_airway(dec1_airway, enc1)  # + x_0_1# + x_7_1# + x_0_1 # 16,96
        logits_airway = self.adapter_out_airway_av(out_airway)

        dec3 = self.decoder5(dec4, enc4) + dec3_airway + x_3_1# + x_4_1#128,12
        dec2 = self.decoder4(dec3, enc3) + self.adapter_a2v_64(dec2_airway) + x_2_1# + x_5_1#64,24
        dec1 = self.decoder3(dec2, enc2) + self.adapter_a2v_32(dec1_airway) + x_1_1# + x_6_1# + x_1_1#32,48
        out = self.decoder2(dec1, enc1) + self.adapter_a2v_16(out_airway)+ x_0_1# + x_7_1# + x_0_1#16,96

        logits = self.adapter_out_av(out)

        # print('1')
        return logits, logits_airway#dualpath
        # return logits  # 第一个版本
        # return logits_airway  # 第一个版本-附加实验-气管
        # return logits  # 第一个版本-附加实验-a/v

class UNETR_Prompt_dualpath_airway(nn.Module):
    """
    UNETR based on: "Hatamizadeh et al.,
    UNETR: Transformers for 3D Medical Image Segmentation <https://arxiv.org/abs/2103.10504>"
    """

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            img_size: Tuple[int, int, int],
            feature_size: int = 16,
            hidden_size: int = 768,
            mlp_dim: int = 3072,
            num_heads: int = 12,
            device: str = "cuda:0",
            pos_embed: str = "perceptron",
            norm_name: Union[Tuple, str] = "instance",
            conv_block: bool = False,
            res_block: bool = True,
            dropout_rate: float = 0.0,
    ) -> None:
        """
        Args:
            in_channels: dimension of input channels.
            out_channels: dimension of output channels.
            img_size: dimension of input image.
            feature_size: dimension of network feature size.
            hidden_size: dimension of hidden layer.
            mlp_dim: dimension of feedforward layer.
            num_heads: number of attention heads.
            pos_embed: position embedding layer type.
            norm_name: feature normalization type and arguments.
            conv_block: bool argument to determine if convolutional block is used.
            res_block: bool argument to determine if residual block is used.
            dropout_rate: faction of the input units to drop.

        Examples::

            # for single channel input 4-channel output with patch size of (96,96,96), feature size of 32 and batch norm
            >>> net = UNETR(in_channels=1, out_channels=4, img_size=(96,96,96), feature_size=32, norm_name='batch')

            # for 4-channel input 3-channel output with patch size of (128,128,128), conv position embedding and instance norm
            >>> net = UNETR(in_channels=4, out_channels=3, img_size=(128,128,128), pos_embed='conv', norm_name='instance')

        """

        super().__init__()

        if not (0 <= dropout_rate <= 1):
            raise AssertionError("dropout_rate should be between 0 and 1.")

        if hidden_size % num_heads != 0:
            raise AssertionError("hidden size should be divisible by num_heads.")

        if pos_embed not in ["conv", "perceptron"]:
            raise KeyError(f"Position embedding layer of type {pos_embed} is not supported.")
        self.device = device
        self.num_layers = 12
        self.patch_size = (16, 16, 16)
        self.feat_size = (
            img_size[0] // self.patch_size[0],
            img_size[1] // self.patch_size[1],
            img_size[2] // self.patch_size[2],
        )
        self.hidden_size = hidden_size
        self.classification = False
        self.vit = ViT(
            in_channels=in_channels,
            img_size=img_size,
            patch_size=self.patch_size,
            hidden_size=hidden_size,
            mlp_dim=mlp_dim,
            num_layers=self.num_layers,
            num_heads=num_heads,
            pos_embed=pos_embed,
            classification=self.classification,
            dropout_rate=dropout_rate,
        )
        self.encoder1 = UnetrBasicBlock(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=feature_size,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.encoder2 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 2,
            num_layer=2,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.encoder3 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 4,
            num_layer=1,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.encoder4 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 8,
            num_layer=0,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.decoder5 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 8,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder5_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 8,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder4 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 8,
            out_channels=feature_size * 4,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder4_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 8,
            out_channels=feature_size * 4,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )



        self.decoder3 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 4,
            out_channels=feature_size * 2,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder3_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 4,
            out_channels=feature_size * 2,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )



        self.decoder2 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 2,
            out_channels=feature_size,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder2_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 2,
            out_channels=feature_size,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )


        self.adapter_out_av = UnetOutBlock(spatial_dims=3, in_channels=feature_size, out_channels=out_channels)  # type: ignore
        self.adapter_out_airway_av = UnetOutBlock(spatial_dims=3, in_channels=feature_size,
                                        out_channels=out_channels)  # type: ignore


        self.device = device
        self.adapter_conv00 = EncoderConv(in_ch=1, out_ch=8)
        self.adapter_conv0x = DCN_Conv(in_ch=1, out_ch=8, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True, device=self.device)
        self.adapter_conv0y = DCN_Conv(in_ch=1, out_ch=8, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True, device=self.device)
        self.adapter_conv0z = DCN_Conv(in_ch=1, out_ch=8, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True, device=self.device)
        self.adapter_conv_3d_self_attention_1 = Conv3DSelfAttention(in_channels=16 * 1, out_channels=16 * 1, kernel_size=3)
        self.adapter_conv0xx = MultiScaleConv3D(in_channels=1, out_channels=16)
        self.adapter_conv1 = EncoderConv(4 * 8, 16)

        self.adapter_conv20 = EncoderConv(in_ch=16, out_ch=8)
        self.adapter_conv2x = DCN_Conv(in_ch=16, out_ch=8, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True, device=self.device)
        self.adapter_conv2y = DCN_Conv(in_ch=16, out_ch=8, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True, device=self.device)
        self.adapter_conv2z = DCN_Conv(in_ch=16, out_ch=8, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True, device=self.device)
        self.adapter_conv_3d_self_attention_2 = Conv3DSelfAttention(in_channels=16 * 2, out_channels=16 * 2, kernel_size=3)
        self.adapter_conv2xx = MultiScaleConv3D(in_channels=16, out_channels=16 * 2)
        self.adapter_conv3 = EncoderConv(4 * 8, 2 * 16)
        #
        self.maxpooling = nn.MaxPool3d(2)
        #
        self.adapter_conv30 = EncoderConv(in_ch=16 * 2, out_ch=8)
        self.adapter_conv3xx = MultiScaleConv3D(in_channels=16 * 2, out_channels=16 * 4)
        self.adapter_conv3x = DCN_Conv(in_ch=16 * 2, out_ch=8, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True, device=self.device)
        self.adapter_conv3y = DCN_Conv(in_ch=16 * 2, out_ch=8, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True, device=self.device)
        self.adapter_conv3z = DCN_Conv(in_ch=16 * 2, out_ch=8, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True, device=self.device)
        self.adapter_conv4 = EncoderConv(4 * 8, 4 * 16)
        #
        # self.adapter_conv40 = EncoderConv(in_ch=16 * 4, out_ch=16 * 4)
        self.adapter_conv4x = MultiScaleConv3D(in_channels=16 * 4, out_channels=16 * 8)
        self.adapter_a2v_64 = MultiScaleConv3D(in_channels=16 * 4, out_channels=16 * 4)
        self.adapter_a2v_32 = MultiScaleConv3D(in_channels=16 * 2, out_channels=16 * 2)
        self.adapter_a2v_16 = MultiScaleConv3D(in_channels=16 * 1, out_channels=16 * 1)
        # self.adapter_conv5 = EncoderConv(8 * 16, 8 * 16)

        #
        # self.PromptBlock = MultiScaleConv3D(in_channels=1, out_channels=16)

        self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)

        # self.adapter_conv6 = EncoderConv(8 * 16, 8 * 16)
        # self.adapter_conv7 = EncoderConv(8 * 16, 4 * 16)
        # self.adapter_conv8 = EncoderConv(4 * 16, 2 * 16)
        # self.adapter_conv9 = EncoderConv(2 * 16, 1 * 16)
        # self.test = AttnBlock()

        self.adapter_conv_3d_self_attention_1 = Conv3DSelfAttention(in_channels=16 * 1, out_channels=16 * 1, kernel_size=3)
        self.adapter_conv_3d_self_attention_2 = Conv3DSelfAttention(in_channels=16 * 2, out_channels=16 * 2, kernel_size=3)
        self.adapter_conv_3d_self_attention_3 = Conv3DSelfAttention(in_channels=16 * 4, out_channels=16 * 4, kernel_size=3)
    def proj_feat(self, x, hidden_size, feat_size):
        x = x.view(x.size(0), feat_size[0], feat_size[1], feat_size[2], hidden_size)
        x = x.permute(0, 4, 1, 2, 3).contiguous()
        return x

    def load_from(self, weights):
        with torch.no_grad():
            res_weight = weights
            # copy weights from patch embedding
            for i in weights["state_dict"]:
                print(i)
            self.vit.patch_embedding.position_embeddings.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.position_embeddings_3d"]
            )
            self.vit.patch_embedding.cls_token.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.cls_token"]
            )
            self.vit.patch_embedding.patch_embeddings[1].weight.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.patch_embeddings.1.weight"]
            )
            self.vit.patch_embedding.patch_embeddings[1].bias.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.patch_embeddings.1.bias"]
            )

            # copy weights from  encoding blocks (default: num of blocks: 12)
            for bname, block in self.vit.blocks.named_children():
                print(block)
                block.loadFrom(weights, n_block=bname)
            # last norm layer of transformer
            self.vit.norm.weight.copy_(weights["state_dict"]["module.transformer.norm.weight"])
            self.vit.norm.bias.copy_(weights["state_dict"]["module.transformer.norm.bias"])

    def forward(self, x_in):
        # print(x_in)
        # x_in = self.PromptBlock(x_in)


        x, hidden_states_out = self.vit(x_in)


        enc1 = self.encoder1(x_in)
        x2 = hidden_states_out[3]
        enc2 = self.encoder2(self.proj_feat(x2, self.hidden_size, self.feat_size))
        x3 = hidden_states_out[6]
        enc3 = self.encoder3(self.proj_feat(x3, self.hidden_size, self.feat_size))
        x4 = hidden_states_out[9]
        enc4 = self.encoder4(self.proj_feat(x4, self.hidden_size, self.feat_size))

        dec4 = self.proj_feat(x, self.hidden_size, self.feat_size)


        # self.adapter_conv00 = EncoderConv(in_ch=1, out_ch=16)
        # self.adapter_conv0x = DCN_Conv(in_ch=1, out_ch=16, kernel_size=9, extend_scope=1.0, morph=0, if_offset=True,
        #                                device=self.device)
        # self.adapter_conv0y = DCN_Conv(in_ch=1, out_ch=16, kernel_size=9, extend_scope=1.0, morph=1, if_offset=True,
        #                                device=self.device)
        # self.adapter_conv0z = DCN_Conv(in_ch=1, out_ch=16, kernel_size=9, extend_scope=1.0, morph=2, if_offset=True,
        #                                device=self.device)
        # self.conv_3d_self_attention_1 = Conv3DSelfAttention(in_channels=16 * 1, out_channels=16 * 1, kernel_size=3)
        # self.adapter_conv0xx = MultiScaleConv3D(in_channels=1, out_channels=16)
        # self.adapter_conv1 = EncoderConv(4 * 16, 16)

        # x_00_0 = self.adapter_conv00(x_in)
        # x_0x_0 = self.adapter_conv0x(x_in)
        # x_0y_0 = self.adapter_conv0y(x_in)
        # x_0z_0 = self.adapter_conv0z(x_in)
        # x_0_1 = self.adapter_conv1(torch.cat([x_0x_0, x_00_0, x_0y_0, x_0z_0], dim=1))
        # x_0_1 = self.adapter_conv_3d_self_attention_1(x_0_1)

        # print(x_0_1.shape)
        #
        # # test = self.test(torch.cat([x_0x_0, x_0y_0, x_0z_0], dim=1))
        # # test = self.test(x_0x_0, x_0y_0, x_0z_0)
        # # x_0_1 = self.adapter_conv1(torch.cat([x_0x_0, x_0y_0, x_0z_0], dim=1))
        # #
        # x_2 = self.maxpooling(x_0_1)
        # x_20_0 = self.adapter_conv20(x_2)
        # x_2x_0 = self.adapter_conv2x(x_2)
        # x_2y_0 = self.adapter_conv2y(x_2)
        # x_2z_0 = self.adapter_conv2z(x_2)
        # x_1_1 = self.adapter_conv3(torch.cat([x_2x_0, x_20_0, x_2y_0, x_2z_0], dim=1))
        # x_1_1 = self.adapter_conv2xx(x_2)
        # x_1_1 = self.adapter_conv_3d_self_attention_2(x_1_1)

        #
        # # concat = torch.cat([x_2x_0, x_2y_0, x_2z_0], dim=1)
        # # x_1_1 = self.adapter_conv3(torch.cat([x_2x_0, x_20_0], dim=1))
        #
        # x_3 = self.maxpooling(x_1_1)
        # x_30_0 = self.adapter_conv30(x_3)
        # x_3x_0 = self.adapter_conv3x(x_3)
        # x_3y_0 = self.adapter_conv3y(x_3)
        # x_3z_0 = self.adapter_conv3z(x_3)
        # x_2_1 = self.adapter_conv4(torch.cat([x_3x_0, x_30_0, x_3y_0, x_3z_0], dim=1))
        # x_2_1 = self.adapter_conv3xx(x_3)
        # x_2_1 = self.adapter_conv_3d_self_attention_3(x_2_1)

        # x_4 = self.maxpooling(x_2_1)
        # x_3_1 = self.adapter_conv4x(x_4)
        # x_4x_0 = self.adapter_conv4x(x_4)
        # x_3_1 = self.adapter_conv5(torch.cat([x_40_0, x_4x_0], dim=1))

        # x_4_1 = self.adapter_conv6(x_3_1)
        #
        # x_5_1 = self.up(x_4_1)
        # x_5_1 = self.adapter_conv7(x_5_1)
        #
        # x_6_1 = self.up(x_5_1)
        # x_6_1 = self.adapter_conv8(x_6_1)
        #
        # x_7_1 = self.up(x_6_1)
        # x_7_1 = self.adapter_conv9(x_7_1)

        dec3_airway = self.decoder5_airway(dec4, enc4)  # + x_3_1# + x_4_1 #128,12
        dec2_airway = self.decoder4_airway(dec3_airway, enc3)  # + x_2_1# + x_5_1 #64,24
        dec1_airway = self.decoder3_airway(dec2_airway, enc2)  # + x_1_1# + x_6_1# + x_1_1 # 32,48
        out_airway = self.decoder2_airway(dec1_airway, enc1)  # + x_0_1# + x_7_1# + x_0_1 # 16,96
        logits_airway = self.adapter_out_airway_av(out_airway)

        dec3 = self.decoder5(dec4, enc4) + dec3_airway #+ x_3_1# + x_4_1#128,12
        dec2 = self.decoder4(dec3, enc3) + self.adapter_a2v_64(dec2_airway) #+ x_2_1# + x_5_1#64,24
        dec1 = self.decoder3(dec2, enc2) + self.adapter_a2v_32(dec1_airway) #+ x_1_1# + x_6_1# + x_1_1#32,48
        out = self.decoder2(dec1, enc1) + self.adapter_a2v_16(out_airway)#+ x_0_1# + x_7_1# + x_0_1#16,96

        logits = self.adapter_out_av(out)

        # print('1')
        return logits, logits_airway#dualpath
        # return logits  # 第一个版本
        # return logits_airway  # 第一个版本-附加实验-气管
        # return logits  # 第一个版本-附加实验-a/v

class UNETR_Prompt_dualpath_dconv(nn.Module):
    """
    UNETR based on: "Hatamizadeh et al.,
    UNETR: Transformers for 3D Medical Image Segmentation <https://arxiv.org/abs/2103.10504>"
    """

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            img_size: Tuple[int, int, int],
            feature_size: int = 16,
            hidden_size: int = 768,
            mlp_dim: int = 3072,
            num_heads: int = 12,
            device: str = "cuda:0",
            pos_embed: str = "perceptron",
            norm_name: Union[Tuple, str] = "instance",
            conv_block: bool = False,
            res_block: bool = True,
            dropout_rate: float = 0.0,
    ) -> None:
        """
        Args:
            in_channels: dimension of input channels.
            out_channels: dimension of output channels.
            img_size: dimension of input image.
            feature_size: dimension of network feature size.
            hidden_size: dimension of hidden layer.
            mlp_dim: dimension of feedforward layer.
            num_heads: number of attention heads.
            pos_embed: position embedding layer type.
            norm_name: feature normalization type and arguments.
            conv_block: bool argument to determine if convolutional block is used.
            res_block: bool argument to determine if residual block is used.
            dropout_rate: faction of the input units to drop.

        Examples::

            # for single channel input 4-channel output with patch size of (96,96,96), feature size of 32 and batch norm
            >>> net = UNETR(in_channels=1, out_channels=4, img_size=(96,96,96), feature_size=32, norm_name='batch')

            # for 4-channel input 3-channel output with patch size of (128,128,128), conv position embedding and instance norm
            >>> net = UNETR(in_channels=4, out_channels=3, img_size=(128,128,128), pos_embed='conv', norm_name='instance')

        """

        super().__init__()

        if not (0 <= dropout_rate <= 1):
            raise AssertionError("dropout_rate should be between 0 and 1.")

        if hidden_size % num_heads != 0:
            raise AssertionError("hidden size should be divisible by num_heads.")

        if pos_embed not in ["conv", "perceptron"]:
            raise KeyError(f"Position embedding layer of type {pos_embed} is not supported.")
        self.device = device
        self.num_layers = 12
        self.patch_size = (16, 16, 16)
        self.feat_size = (
            img_size[0] // self.patch_size[0],
            img_size[1] // self.patch_size[1],
            img_size[2] // self.patch_size[2],
        )
        self.hidden_size = hidden_size
        self.classification = False
        self.vit = ViT(
            in_channels=in_channels,
            img_size=img_size,
            patch_size=self.patch_size,
            hidden_size=hidden_size,
            mlp_dim=mlp_dim,
            num_layers=self.num_layers,
            num_heads=num_heads,
            pos_embed=pos_embed,
            classification=self.classification,
            dropout_rate=dropout_rate,
        )
        self.encoder1 = UnetrBasicBlock(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=feature_size,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.encoder2 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 2,
            num_layer=2,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.encoder3 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 4,
            num_layer=1,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.encoder4 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 8,
            num_layer=0,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.decoder5 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 8,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder5_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 8,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder4 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 8,
            out_channels=feature_size * 4,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder4_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 8,
            out_channels=feature_size * 4,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )



        self.decoder3 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 4,
            out_channels=feature_size * 2,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder3_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 4,
            out_channels=feature_size * 2,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )



        self.decoder2 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 2,
            out_channels=feature_size,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder2_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 2,
            out_channels=feature_size,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )


        self.adapter_out_av = UnetOutBlock(spatial_dims=3, in_channels=feature_size, out_channels=out_channels)  # type: ignore
        self.adapter_out_airway_av = UnetOutBlock(spatial_dims=3, in_channels=feature_size,
                                        out_channels=out_channels)  # type: ignore


        self.device = device
        self.adapter_conv00 = EncoderConv(in_ch=1, out_ch=8)
        self.adapter_conv0x = DCN_Conv(in_ch=1, out_ch=8, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True, device=self.device)
        self.adapter_conv0y = DCN_Conv(in_ch=1, out_ch=8, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True, device=self.device)
        self.adapter_conv0z = DCN_Conv(in_ch=1, out_ch=8, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True, device=self.device)
        self.adapter_conv_3d_self_attention_1 = Conv3DSelfAttention(in_channels=16 * 1, out_channels=16 * 1, kernel_size=3)
        self.adapter_conv0xx = MultiScaleConv3D(in_channels=1, out_channels=16)
        self.adapter_conv1 = EncoderConv(4 * 8, 16)

        self.adapter_conv20 = EncoderConv(in_ch=16, out_ch=8)
        self.adapter_conv2x = DCN_Conv(in_ch=16, out_ch=8, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True, device=self.device)
        self.adapter_conv2y = DCN_Conv(in_ch=16, out_ch=8, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True, device=self.device)
        self.adapter_conv2z = DCN_Conv(in_ch=16, out_ch=8, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True, device=self.device)
        self.adapter_conv_3d_self_attention_2 = Conv3DSelfAttention(in_channels=16 * 2, out_channels=16 * 2, kernel_size=3)
        self.adapter_conv2xx = MultiScaleConv3D(in_channels=16, out_channels=16 * 2)
        self.adapter_conv3 = EncoderConv(4 * 8, 2 * 16)
        #
        self.maxpooling = nn.MaxPool3d(2)
        #
        self.adapter_conv30 = EncoderConv(in_ch=16 * 2, out_ch=8)
        self.adapter_conv3xx = MultiScaleConv3D(in_channels=16 * 2, out_channels=16 * 4)
        self.adapter_conv3x = DCN_Conv(in_ch=16 * 2, out_ch=8, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True, device=self.device)
        self.adapter_conv3y = DCN_Conv(in_ch=16 * 2, out_ch=8, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True, device=self.device)
        self.adapter_conv3z = DCN_Conv(in_ch=16 * 2, out_ch=8, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True, device=self.device)
        self.adapter_conv4 = EncoderConv(4 * 8, 4 * 16)
        #
        # self.adapter_conv40 = EncoderConv(in_ch=16 * 4, out_ch=16 * 4)
        self.adapter_conv4x = MultiScaleConv3D(in_channels=16 * 4, out_channels=16 * 8)
        self.adapter_a2v_64 = MultiScaleConv3D(in_channels=16 * 4, out_channels=16 * 4)
        self.adapter_a2v_32 = MultiScaleConv3D(in_channels=16 * 2, out_channels=16 * 2)
        self.adapter_a2v_16 = MultiScaleConv3D(in_channels=16 * 1, out_channels=16 * 1)
        # self.adapter_conv5 = EncoderConv(8 * 16, 8 * 16)

        #
        # self.PromptBlock = MultiScaleConv3D(in_channels=1, out_channels=16)

        self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)

        # self.adapter_conv6 = EncoderConv(8 * 16, 8 * 16)
        # self.adapter_conv7 = EncoderConv(8 * 16, 4 * 16)
        # self.adapter_conv8 = EncoderConv(4 * 16, 2 * 16)
        # self.adapter_conv9 = EncoderConv(2 * 16, 1 * 16)
        # self.test = AttnBlock()

        self.adapter_conv_3d_self_attention_1 = Conv3DSelfAttention(in_channels=16 * 1, out_channels=16 * 1, kernel_size=3)
        self.adapter_conv_3d_self_attention_2 = Conv3DSelfAttention(in_channels=16 * 2, out_channels=16 * 2, kernel_size=3)
        self.adapter_conv_3d_self_attention_3 = Conv3DSelfAttention(in_channels=16 * 4, out_channels=16 * 4, kernel_size=3)
    def proj_feat(self, x, hidden_size, feat_size):
        x = x.view(x.size(0), feat_size[0], feat_size[1], feat_size[2], hidden_size)
        x = x.permute(0, 4, 1, 2, 3).contiguous()
        return x

    def load_from(self, weights):
        with torch.no_grad():
            res_weight = weights
            # copy weights from patch embedding
            for i in weights["state_dict"]:
                print(i)
            self.vit.patch_embedding.position_embeddings.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.position_embeddings_3d"]
            )
            self.vit.patch_embedding.cls_token.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.cls_token"]
            )
            self.vit.patch_embedding.patch_embeddings[1].weight.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.patch_embeddings.1.weight"]
            )
            self.vit.patch_embedding.patch_embeddings[1].bias.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.patch_embeddings.1.bias"]
            )

            # copy weights from  encoding blocks (default: num of blocks: 12)
            for bname, block in self.vit.blocks.named_children():
                print(block)
                block.loadFrom(weights, n_block=bname)
            # last norm layer of transformer
            self.vit.norm.weight.copy_(weights["state_dict"]["module.transformer.norm.weight"])
            self.vit.norm.bias.copy_(weights["state_dict"]["module.transformer.norm.bias"])

    def forward(self, x_in):
        # print(x_in)
        # x_in = self.PromptBlock(x_in)


        x, hidden_states_out = self.vit(x_in)


        enc1 = self.encoder1(x_in)
        x2 = hidden_states_out[3]
        enc2 = self.encoder2(self.proj_feat(x2, self.hidden_size, self.feat_size))
        x3 = hidden_states_out[6]
        enc3 = self.encoder3(self.proj_feat(x3, self.hidden_size, self.feat_size))
        x4 = hidden_states_out[9]
        enc4 = self.encoder4(self.proj_feat(x4, self.hidden_size, self.feat_size))

        dec4 = self.proj_feat(x, self.hidden_size, self.feat_size)


        # self.adapter_conv00 = EncoderConv(in_ch=1, out_ch=16)
        # self.adapter_conv0x = DCN_Conv(in_ch=1, out_ch=16, kernel_size=9, extend_scope=1.0, morph=0, if_offset=True,
        #                                device=self.device)
        # self.adapter_conv0y = DCN_Conv(in_ch=1, out_ch=16, kernel_size=9, extend_scope=1.0, morph=1, if_offset=True,
        #                                device=self.device)
        # self.adapter_conv0z = DCN_Conv(in_ch=1, out_ch=16, kernel_size=9, extend_scope=1.0, morph=2, if_offset=True,
        #                                device=self.device)
        # self.conv_3d_self_attention_1 = Conv3DSelfAttention(in_channels=16 * 1, out_channels=16 * 1, kernel_size=3)
        # self.adapter_conv0xx = MultiScaleConv3D(in_channels=1, out_channels=16)
        # self.adapter_conv1 = EncoderConv(4 * 16, 16)

        x_00_0 = self.adapter_conv00(x_in)
        x_0x_0 = self.adapter_conv0x(x_in)
        x_0y_0 = self.adapter_conv0y(x_in)
        x_0z_0 = self.adapter_conv0z(x_in)
        x_0_1 = self.adapter_conv1(torch.cat([x_0x_0, x_00_0, x_0y_0, x_0z_0], dim=1))
        # x_0_1 = self.adapter_conv_3d_self_attention_1(x_0_1)

        # print(x_0_1.shape)
        #
        # # test = self.test(torch.cat([x_0x_0, x_0y_0, x_0z_0], dim=1))
        # # test = self.test(x_0x_0, x_0y_0, x_0z_0)
        # # x_0_1 = self.adapter_conv1(torch.cat([x_0x_0, x_0y_0, x_0z_0], dim=1))
        # #
        x_2 = self.maxpooling(x_0_1)
        # x_20_0 = self.adapter_conv20(x_2)
        # x_2x_0 = self.adapter_conv2x(x_2)
        # x_2y_0 = self.adapter_conv2y(x_2)
        # x_2z_0 = self.adapter_conv2z(x_2)
        # x_1_1 = self.adapter_conv3(torch.cat([x_2x_0, x_20_0, x_2y_0, x_2z_0], dim=1))
        x_1_1 = self.adapter_conv2xx(x_2)
        # x_1_1 = self.adapter_conv_3d_self_attention_2(x_1_1)

        #
        # # concat = torch.cat([x_2x_0, x_2y_0, x_2z_0], dim=1)
        # # x_1_1 = self.adapter_conv3(torch.cat([x_2x_0, x_20_0], dim=1))
        #
        x_3 = self.maxpooling(x_1_1)
        # x_30_0 = self.adapter_conv30(x_3)
        # x_3x_0 = self.adapter_conv3x(x_3)
        # x_3y_0 = self.adapter_conv3y(x_3)
        # x_3z_0 = self.adapter_conv3z(x_3)
        # x_2_1 = self.adapter_conv4(torch.cat([x_3x_0, x_30_0, x_3y_0, x_3z_0], dim=1))
        x_2_1 = self.adapter_conv3xx(x_3)
        # x_2_1 = self.adapter_conv_3d_self_attention_3(x_2_1)

        x_4 = self.maxpooling(x_2_1)
        x_3_1 = self.adapter_conv4x(x_4)
        # x_4x_0 = self.adapter_conv4x(x_4)
        # x_3_1 = self.adapter_conv5(torch.cat([x_40_0, x_4x_0], dim=1))

        # x_4_1 = self.adapter_conv6(x_3_1)
        #
        # x_5_1 = self.up(x_4_1)
        # x_5_1 = self.adapter_conv7(x_5_1)
        #
        # x_6_1 = self.up(x_5_1)
        # x_6_1 = self.adapter_conv8(x_6_1)
        #
        # x_7_1 = self.up(x_6_1)
        # x_7_1 = self.adapter_conv9(x_7_1)

        # dec3_airway = self.decoder5_airway(dec4, enc4)  # + x_3_1# + x_4_1 #128,12
        # dec2_airway = self.decoder4_airway(dec3_airway, enc3)  # + x_2_1# + x_5_1 #64,24
        # dec1_airway = self.decoder3_airway(dec2_airway, enc2)  # + x_1_1# + x_6_1# + x_1_1 # 32,48
        # out_airway = self.decoder2_airway(dec1_airway, enc1)  # + x_0_1# + x_7_1# + x_0_1 # 16,96
        # logits_airway = self.adapter_out_airway_av(out_airway)

        dec3 = self.decoder5(dec4, enc4) + x_3_1# + x_4_1#128,12
        dec2 = self.decoder4(dec3, enc3) + x_2_1# + x_5_1#64,24
        dec1 = self.decoder3(dec2, enc2) + x_1_1# + x_6_1# + x_1_1#32,48
        out = self.decoder2(dec1, enc1) + x_0_1# + x_7_1# + x_0_1#16,96

        logits = self.adapter_out_av(out)

        # print('1')
        return logits#dualpath
        # return logits  # 第一个版本
        # return logits_airway  # 第一个版本-附加实验-气管
        # return logits  # 第一个版本-附加实验-a/v

class UNETR_vis_CA(nn.Module):

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            img_size: Tuple[int, int, int],
            feature_size: int = 16,
            hidden_size: int = 768,
            mlp_dim: int = 3072,
            num_heads: int = 12,
            device: str = "cuda:0",
            pos_embed: str = "perceptron",
            norm_name: Union[Tuple, str] = "instance",
            conv_block: bool = False,
            res_block: bool = True,
            dropout_rate: float = 0.0,
    ) -> None:
        super().__init__()

        if not (0 <= dropout_rate <= 1):
            raise AssertionError("dropout_rate should be between 0 and 1.")

        if hidden_size % num_heads != 0:
            raise AssertionError("hidden size should be divisible by num_heads.")

        if pos_embed not in ["conv", "perceptron"]:
            raise KeyError(f"Position embedding layer of type {pos_embed} is not supported.")
        self.device = device
        self.num_layers = 12
        self.patch_size = (16, 16, 16)
        self.feat_size = (
            img_size[0] // self.patch_size[0],
            img_size[1] // self.patch_size[1],
            img_size[2] // self.patch_size[2],
        )
        self.hidden_size = hidden_size
        self.classification = False
        self.vit = ViT(
            in_channels=in_channels,
            img_size=img_size,
            patch_size=self.patch_size,
            hidden_size=hidden_size,
            mlp_dim=mlp_dim,
            num_layers=self.num_layers,
            num_heads=num_heads,
            pos_embed=pos_embed,
            classification=self.classification,
            dropout_rate=dropout_rate,
        )
        self.encoder1 = UnetrBasicBlock(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=feature_size,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.encoder2 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 2,
            num_layer=2,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.encoder3 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 4,
            num_layer=1,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.encoder4 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 8,
            num_layer=0,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.decoder5 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 8,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder5_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 8,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder4 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 8,
            out_channels=feature_size * 4,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder4_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 8,
            out_channels=feature_size * 4,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )



        self.decoder3 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 4,
            out_channels=feature_size * 2,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder3_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 4,
            out_channels=feature_size * 2,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )



        self.decoder2 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 2,
            out_channels=feature_size,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.decoder2_airway = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 2,
            out_channels=feature_size,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )


        self.adapter_out_av = UnetOutBlock(spatial_dims=3, in_channels=feature_size, out_channels=out_channels)  # type: ignore
        self.adapter_out_airway_av = UnetOutBlock(spatial_dims=3, in_channels=feature_size,
                                        out_channels=out_channels)  # type: ignore


        self.device = device
        self.adapter_conv00 = EncoderConv(in_ch=1, out_ch=8)
        self.adapter_conv0x = DCN_Conv(in_ch=1, out_ch=8, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True, device=self.device)
        self.adapter_conv0y = DCN_Conv(in_ch=1, out_ch=8, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True, device=self.device)
        self.adapter_conv0z = DCN_Conv(in_ch=1, out_ch=8, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True, device=self.device)
        self.adapter_conv_3d_self_attention_1 = Conv3DSelfAttention(in_channels=16 * 1, out_channels=16 * 1, kernel_size=3)
        self.adapter_conv0xx = MultiScaleConv3D(in_channels=1, out_channels=16)
        self.adapter_conv1 = EncoderConv(4 * 8, 16)

        self.adapter_conv20 = EncoderConv(in_ch=16, out_ch=8)
        self.adapter_conv2x = DCN_Conv(in_ch=16, out_ch=8, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True, device=self.device)
        self.adapter_conv2y = DCN_Conv(in_ch=16, out_ch=8, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True, device=self.device)
        self.adapter_conv2z = DCN_Conv(in_ch=16, out_ch=8, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True, device=self.device)
        self.adapter_conv_3d_self_attention_2 = Conv3DSelfAttention(in_channels=16 * 2, out_channels=16 * 2, kernel_size=3)
        self.adapter_conv2xx = MultiScaleConv3D(in_channels=16, out_channels=16 * 2)
        self.adapter_conv3 = EncoderConv(4 * 8, 2 * 16)
        #
        self.maxpooling = nn.MaxPool3d(2)
        #
        self.adapter_conv30 = EncoderConv(in_ch=16 * 2, out_ch=8)
        self.adapter_conv3xx = MultiScaleConv3D(in_channels=16 * 2, out_channels=16 * 4)
        self.adapter_conv3x = DCN_Conv(in_ch=16 * 2, out_ch=8, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True, device=self.device)
        self.adapter_conv3y = DCN_Conv(in_ch=16 * 2, out_ch=8, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True, device=self.device)
        self.adapter_conv3z = DCN_Conv(in_ch=16 * 2, out_ch=8, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True, device=self.device)
        self.adapter_conv4 = EncoderConv(4 * 8, 4 * 16)
        #
        # self.adapter_conv40 = EncoderConv(in_ch=16 * 4, out_ch=16 * 4)
        self.adapter_conv4x = MultiScaleConv3D(in_channels=16 * 4, out_channels=16 * 8)
        self.adapter_a2v_64 = MultiScaleConv3D(in_channels=16 * 4, out_channels=16 * 4)
        self.adapter_a2v_32 = MultiScaleConv3D(in_channels=16 * 2, out_channels=16 * 2)
        self.adapter_a2v_16 = MultiScaleConv3D(in_channels=16 * 1, out_channels=16 * 1)
        # self.adapter_conv5 = EncoderConv(8 * 16, 8 * 16)

        #
        # self.PromptBlock = MultiScaleConv3D(in_channels=1, out_channels=16)

        self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)

        # self.adapter_conv6 = EncoderConv(8 * 16, 8 * 16)
        # self.adapter_conv7 = EncoderConv(8 * 16, 4 * 16)
        # self.adapter_conv8 = EncoderConv(4 * 16, 2 * 16)
        # self.adapter_conv9 = EncoderConv(2 * 16, 1 * 16)
        # self.test = AttnBlock()

        self.adapter_conv_3d_self_attention_1 = Conv3DSelfAttention(in_channels=16 * 1, out_channels=16 * 1, kernel_size=3)
        self.adapter_conv_3d_self_attention_2 = Conv3DSelfAttention(in_channels=16 * 2, out_channels=16 * 2, kernel_size=3)
        self.adapter_conv_3d_self_attention_3 = Conv3DSelfAttention(in_channels=16 * 4, out_channels=16 * 4, kernel_size=3)
    def proj_feat(self, x, hidden_size, feat_size):
        x = x.view(x.size(0), feat_size[0], feat_size[1], feat_size[2], hidden_size)
        x = x.permute(0, 4, 1, 2, 3).contiguous()
        return x

    def load_from(self, weights):
        with torch.no_grad():
            res_weight = weights
            # copy weights from patch embedding
            for i in weights["state_dict"]:
                print(i)
            self.vit.patch_embedding.position_embeddings.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.position_embeddings_3d"]
            )
            self.vit.patch_embedding.cls_token.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.cls_token"]
            )
            self.vit.patch_embedding.patch_embeddings[1].weight.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.patch_embeddings.1.weight"]
            )
            self.vit.patch_embedding.patch_embeddings[1].bias.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.patch_embeddings.1.bias"]
            )

            # copy weights from  encoding blocks (default: num of blocks: 12)
            for bname, block in self.vit.blocks.named_children():
                print(block)
                block.loadFrom(weights, n_block=bname)
            # last norm layer of transformer
            self.vit.norm.weight.copy_(weights["state_dict"]["module.transformer.norm.weight"])
            self.vit.norm.bias.copy_(weights["state_dict"]["module.transformer.norm.bias"])

    def forward(self, x_in):
        # print(x_in)
        # x_in = self.PromptBlock(x_in)


        x, hidden_states_out = self.vit(x_in)


        enc1 = self.encoder1(x_in)
        x2 = hidden_states_out[3]
        enc2 = self.encoder2(self.proj_feat(x2, self.hidden_size, self.feat_size))
        x3 = hidden_states_out[6]
        enc3 = self.encoder3(self.proj_feat(x3, self.hidden_size, self.feat_size))
        x4 = hidden_states_out[9]
        enc4 = self.encoder4(self.proj_feat(x4, self.hidden_size, self.feat_size))

        dec4 = self.proj_feat(x, self.hidden_size, self.feat_size)


        dec3_airway = self.decoder5_airway(dec4, enc4)  # + x_3_1# + x_4_1 #128,12
        dec2_airway = self.decoder4_airway(dec3_airway, enc3)  # + x_2_1# + x_5_1 #64,24
        dec1_airway = self.decoder3_airway(dec2_airway, enc2)  # + x_1_1# + x_6_1# + x_1_1 # 32,48
        out_airway = self.decoder2_airway(dec1_airway, enc1)  # + x_0_1# + x_7_1# + x_0_1 # 16,96
        logits_airway = self.adapter_out_airway_av(out_airway)

        dec3 = self.decoder5(dec4, enc4) + dec3_airway
        dec2 = self.decoder4(dec3, enc3) + self.adapter_a2v_64(dec2_airway)
        dec1 = self.decoder3(dec2, enc2) + self.adapter_a2v_32(dec1_airway)
        out = self.decoder2(dec1, enc1) + self.adapter_a2v_16(out_airway)

        logits = self.adapter_out_av(out)

        # print('1')
        return logits, logits_airway#dualpath
        # return logits  # 第一个版本
        # return logits_airway  # 第一个版本-附加实验-气管
        # return logits  # 第一个版本-附加实验-a/v

class UNETR_Prompt_light(nn.Module):
    """
    UNETR based on: "Hatamizadeh et al.,
    UNETR: Transformers for 3D Medical Image Segmentation <https://arxiv.org/abs/2103.10504>"
    """

    def __init__(
            self,
            in_channels: int,
            out_channels: int,
            img_size: Tuple[int, int, int],
            feature_size: int = 16,
            hidden_size: int = 768,
            mlp_dim: int = 3072,
            num_heads: int = 12,
            device: str = "cuda:0",
            pos_embed: str = "perceptron",
            norm_name: Union[Tuple, str] = "instance",
            conv_block: bool = False,
            res_block: bool = True,
            dropout_rate: float = 0.0,
    ) -> None:
        """
        Args:
            in_channels: dimension of input channels.
            out_channels: dimension of output channels.
            img_size: dimension of input image.
            feature_size: dimension of network feature size.
            hidden_size: dimension of hidden layer.
            mlp_dim: dimension of feedforward layer.
            num_heads: number of attention heads.
            pos_embed: position embedding layer type.
            norm_name: feature normalization type and arguments.
            conv_block: bool argument to determine if convolutional block is used.
            res_block: bool argument to determine if residual block is used.
            dropout_rate: faction of the input units to drop.

        Examples::

            # for single channel input 4-channel output with patch size of (96,96,96), feature size of 32 and batch norm
            >>> net = UNETR(in_channels=1, out_channels=4, img_size=(96,96,96), feature_size=32, norm_name='batch')

            # for 4-channel input 3-channel output with patch size of (128,128,128), conv position embedding and instance norm
            >>> net = UNETR(in_channels=4, out_channels=3, img_size=(128,128,128), pos_embed='conv', norm_name='instance')

        """

        super().__init__()

        if not (0 <= dropout_rate <= 1):
            raise AssertionError("dropout_rate should be between 0 and 1.")

        if hidden_size % num_heads != 0:
            raise AssertionError("hidden size should be divisible by num_heads.")

        if pos_embed not in ["conv", "perceptron"]:
            raise KeyError(f"Position embedding layer of type {pos_embed} is not supported.")
        self.device = device
        self.num_layers = 12
        self.patch_size = (16, 16, 16)
        self.feat_size = (
            img_size[0] // self.patch_size[0],
            img_size[1] // self.patch_size[1],
            img_size[2] // self.patch_size[2],
        )
        self.hidden_size = hidden_size
        self.classification = False
        self.vit = ViT(
            in_channels=in_channels,
            img_size=img_size,
            patch_size=self.patch_size,
            hidden_size=hidden_size,
            mlp_dim=mlp_dim,
            num_layers=self.num_layers,
            num_heads=num_heads,
            pos_embed=pos_embed,
            classification=self.classification,
            dropout_rate=dropout_rate,
        )
        self.encoder1 = UnetrBasicBlock(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=feature_size,
            kernel_size=3,
            stride=1,
            norm_name=norm_name,
            res_block=res_block,
        )
        self.encoder2 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 2,
            num_layer=2,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.encoder3 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 4,
            num_layer=1,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.encoder4 = UnetrPrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 8,
            num_layer=0,
            kernel_size=3,
            stride=1,
            upsample_kernel_size=2,
            norm_name=norm_name,
            conv_block=conv_block,
            res_block=res_block,
        )
        self.decoder5 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=hidden_size,
            out_channels=feature_size * 8,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        # self.decoder5_airway = UnetrUpBlock(
        #     spatial_dims=3,
        #     in_channels=hidden_size,
        #     out_channels=feature_size * 8,
        #     kernel_size=3,
        #     upsample_kernel_size=2,
        #     norm_name=norm_name,
        #     res_block=res_block,
        # )
        self.decoder5_airway = UltraLiteUnetrUpBlock(f_in_channels=768, f_out_channels=128, skip_in_channels=128, skip_out_channels=128)

        self.decoder4 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 8,
            out_channels=feature_size * 4,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        # self.decoder4_airway = UnetrUpBlock(
        #     spatial_dims=3,
        #     in_channels=feature_size * 8,
        #     out_channels=feature_size * 4,
        #     kernel_size=3,
        #     upsample_kernel_size=2,
        #     norm_name=norm_name,
        #     res_block=res_block,
        # )
        self.decoder4_airway = UltraLiteUnetrUpBlock(f_in_channels=feature_size * 8, f_out_channels=feature_size * 4, skip_in_channels=feature_size * 4,
                                                     skip_out_channels=feature_size * 4)
        self.decoder3 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 4,
            out_channels=feature_size * 2,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        # self.decoder3_airway = UnetrUpBlock(
        #     spatial_dims=3,
        #     in_channels=feature_size * 4,
        #     out_channels=feature_size * 2,
        #     kernel_size=3,
        #     upsample_kernel_size=2,
        #     norm_name=norm_name,
        #     res_block=res_block,
        # )
        self.decoder3_airway = UltraLiteUnetrUpBlock(f_in_channels=feature_size * 4, f_out_channels=feature_size * 2,
                                                     skip_in_channels=feature_size * 2,
                                                     skip_out_channels=feature_size * 2)


        self.decoder2 = UnetrUpBlock(
            spatial_dims=3,
            in_channels=feature_size * 2,
            out_channels=feature_size,
            kernel_size=3,
            upsample_kernel_size=2,
            norm_name=norm_name,
            res_block=res_block,
        )
        # self.decoder2_airway = UnetrUpBlock(
        #     spatial_dims=3,
        #     in_channels=feature_size * 2,
        #     out_channels=feature_size,
        #     kernel_size=3,
        #     upsample_kernel_size=2,
        #     norm_name=norm_name,
        #     res_block=res_block,
        # )
        self.decoder2_airway = UltraLiteUnetrUpBlock(f_in_channels=feature_size * 2, f_out_channels=feature_size * 1,
                                                     skip_in_channels=feature_size * 1,
                                                     skip_out_channels=feature_size * 1)

        self.adapter_out_av = UnetOutBlock(spatial_dims=3, in_channels=feature_size, out_channels=out_channels)  # type: ignore
        self.adapter_out_airway_av = UnetOutBlock(spatial_dims=3, in_channels=feature_size,
                                        out_channels=out_channels)  # type: ignore


        # self.device = device
        # self.adapter_conv00 = EncoderConv(in_ch=1, out_ch=8)
        # self.adapter_conv0x = DCN_Conv(in_ch=1, out_ch=8, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True, device=self.device)
        # self.adapter_conv0y = DCN_Conv(in_ch=1, out_ch=8, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True, device=self.device)
        # self.adapter_conv0z = DCN_Conv(in_ch=1, out_ch=8, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True, device=self.device)
        # self.adapter_conv_3d_self_attention_1 = Conv3DSelfAttention(in_channels=16 * 1, out_channels=16 * 1, kernel_size=3)
        # self.adapter_conv0xx = MultiScaleConv3D(in_channels=1, out_channels=16)
        self.adapter_conv1 = EncoderConv(1, 16)
        #
        # self.adapter_conv20 = EncoderConv(in_ch=16, out_ch=8)
        # self.adapter_conv2x = DCN_Conv(in_ch=16, out_ch=8, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True, device=self.device)
        # self.adapter_conv2y = DCN_Conv(in_ch=16, out_ch=8, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True, device=self.device)
        # self.adapter_conv2z = DCN_Conv(in_ch=16, out_ch=8, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True, device=self.device)
        # self.adapter_conv_3d_self_attention_2 = Conv3DSelfAttention(in_channels=16 * 2, out_channels=16 * 2, kernel_size=3)
        self.adapter_conv2 = EncoderConv(16, 16 * 2)
        self.adapter_conv3 = EncoderConv(16 * 2, 16 * 4)
        # #
        self.maxpooling = nn.MaxPool3d(2)
        # #
        # self.adapter_conv30 = EncoderConv(in_ch=16 * 2, out_ch=8)
        # self.adapter_conv3xx = MultiScaleConv3D(in_channels=16 * 2, out_channels=16 * 4)
        # self.adapter_conv3x = DCN_Conv(in_ch=16 * 2, out_ch=8, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True, device=self.device)
        # self.adapter_conv3y = DCN_Conv(in_ch=16 * 2, out_ch=8, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True, device=self.device)
        # self.adapter_conv3z = DCN_Conv(in_ch=16 * 2, out_ch=8, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True, device=self.device)
        self.adapter_conv4 = EncoderConv(16 * 4, 16 * 8)
        # #
        # # self.adapter_conv40 = EncoderConv(in_ch=16 * 4, out_ch=16 * 4)
        # self.adapter_conv4x = MultiScaleConv3D(in_channels=16 * 4, out_channels=16 * 8)
        # self.adapter_a2v_64 = MultiScaleConv3D(in_channels=16 * 4, out_channels=16 * 4)
        # self.adapter_a2v_32 = MultiScaleConv3D(in_channels=16 * 2, out_channels=16 * 2)
        # self.adapter_a2v_16 = MultiScaleConv3D(in_channels=16 * 1, out_channels=16 * 1)
        # self.adapter_conv5 = EncoderConv(8 * 16, 8 * 16)

        #
        # self.PromptBlock = MultiScaleConv3D(in_channels=1, out_channels=16)

        self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True)

        # self.adapter_conv6 = EncoderConv(8 * 16, 8 * 16)
        # self.adapter_conv7 = EncoderConv(8 * 16, 4 * 16)
        # self.adapter_conv8 = EncoderConv(4 * 16, 2 * 16)
        # self.adapter_conv9 = EncoderConv(2 * 16, 1 * 16)
        # self.test = AttnBlock()

        # self.adapter_conv_3d_self_attention_1 = Conv3DSelfAttention(in_channels=16 * 1, out_channels=16 * 1, kernel_size=3)
        # self.adapter_conv_3d_self_attention_2 = Conv3DSelfAttention(in_channels=16 * 2, out_channels=16 * 2, kernel_size=3)
        # self.adapter_conv_3d_self_attention_3 = Conv3DSelfAttention(in_channels=16 * 4, out_channels=16 * 4, kernel_size=3)
    def proj_feat(self, x, hidden_size, feat_size):
        x = x.view(x.size(0), feat_size[0], feat_size[1], feat_size[2], hidden_size)
        x = x.permute(0, 4, 1, 2, 3).contiguous()
        return x

    def load_from(self, weights):
        with torch.no_grad():
            res_weight = weights
            # copy weights from patch embedding
            for i in weights["state_dict"]:
                print(i)
            self.vit.patch_embedding.position_embeddings.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.position_embeddings_3d"]
            )
            self.vit.patch_embedding.cls_token.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.cls_token"]
            )
            self.vit.patch_embedding.patch_embeddings[1].weight.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.patch_embeddings.1.weight"]
            )
            self.vit.patch_embedding.patch_embeddings[1].bias.copy_(
                weights["state_dict"]["module.transformer.patch_embedding.patch_embeddings.1.bias"]
            )

            # copy weights from  encoding blocks (default: num of blocks: 12)
            for bname, block in self.vit.blocks.named_children():
                print(block)
                block.loadFrom(weights, n_block=bname)
            # last norm layer of transformer
            self.vit.norm.weight.copy_(weights["state_dict"]["module.transformer.norm.weight"])
            self.vit.norm.bias.copy_(weights["state_dict"]["module.transformer.norm.bias"])

    def forward(self, x_in):
        # print(x_in)
        # x_in = self.PromptBlock(x_in)


        x, hidden_states_out = self.vit(x_in)
        x_1 = self.adapter_conv1(x_in)
        x_1_clone = x_1.clone()
        enc1 = self.encoder1(x_in) + x_1
        x_1 = self.maxpooling(x_1)


        x2 = hidden_states_out[3]
        x_2 = self.adapter_conv2(x_1)
        x_2_clone = x_2.clone()
        enc2 = self.encoder2(self.proj_feat(x2, self.hidden_size, self.feat_size)) + x_2
        x_2 = self.maxpooling(x_2)


        x3 = hidden_states_out[6]
        x_3 = self.adapter_conv3(x_2)
        x_3_clone = x_3.clone()
        enc3 = self.encoder3(self.proj_feat(x3, self.hidden_size, self.feat_size)) + x_3
        x_3 = self.maxpooling(x_3)


        x4 = hidden_states_out[9]
        x_4 = self.adapter_conv4(x_3)
        x_4_clone = x_4.clone()
        enc4 = self.encoder4(self.proj_feat(x4, self.hidden_size, self.feat_size)) + x_4

        dec4 = self.proj_feat(x, self.hidden_size, self.feat_size)


        # self.adapter_conv00 = EncoderConv(in_ch=1, out_ch=16)
        # self.adapter_conv0x = DCN_Conv(in_ch=1, out_ch=16, kernel_size=9, extend_scope=1.0, morph=0, if_offset=True,
        #                                device=self.device)
        # self.adapter_conv0y = DCN_Conv(in_ch=1, out_ch=16, kernel_size=9, extend_scope=1.0, morph=1, if_offset=True,
        #                                device=self.device)
        # self.adapter_conv0z = DCN_Conv(in_ch=1, out_ch=16, kernel_size=9, extend_scope=1.0, morph=2, if_offset=True,
        #                                device=self.device)
        # self.conv_3d_self_attention_1 = Conv3DSelfAttention(in_channels=16 * 1, out_channels=16 * 1, kernel_size=3)
        # self.adapter_conv0xx = MultiScaleConv3D(in_channels=1, out_channels=16)
        # self.adapter_conv1 = EncoderConv(4 * 16, 16)

        # x_00_0 = self.adapter_conv00(x_in)
        # x_0x_0 = self.adapter_conv0x(x_in)
        # x_0y_0 = self.adapter_conv0y(x_in)
        # x_0z_0 = self.adapter_conv0z(x_in)
        # x_0_1 = self.adapter_conv1(torch.cat([x_0x_0, x_00_0, x_0y_0, x_0z_0], dim=1))
        # x_0_1 = self.adapter_conv_3d_self_attention_1(x_0_1)

        # print(x_0_1.shape)
        #
        # # test = self.test(torch.cat([x_0x_0, x_0y_0, x_0z_0], dim=1))
        # # test = self.test(x_0x_0, x_0y_0, x_0z_0)
        # # x_0_1 = self.adapter_conv1(torch.cat([x_0x_0, x_0y_0, x_0z_0], dim=1))
        # #
        # x_2 = self.maxpooling(x_0_1)
        # x_20_0 = self.adapter_conv20(x_2)
        # x_2x_0 = self.adapter_conv2x(x_2)
        # x_2y_0 = self.adapter_conv2y(x_2)
        # x_2z_0 = self.adapter_conv2z(x_2)
        # x_1_1 = self.adapter_conv3(torch.cat([x_2x_0, x_20_0, x_2y_0, x_2z_0], dim=1))
        # x_1_1 = self.adapter_conv2xx(x_2)
        # x_1_1 = self.adapter_conv_3d_self_attention_2(x_1_1)

        #
        # # concat = torch.cat([x_2x_0, x_2y_0, x_2z_0], dim=1)
        # # x_1_1 = self.adapter_conv3(torch.cat([x_2x_0, x_20_0], dim=1))
        #
        # x_3 = self.maxpooling(x_1_1)
        # x_30_0 = self.adapter_conv30(x_3)
        # x_3x_0 = self.adapter_conv3x(x_3)
        # x_3y_0 = self.adapter_conv3y(x_3)
        # x_3z_0 = self.adapter_conv3z(x_3)
        # x_2_1 = self.adapter_conv4(torch.cat([x_3x_0, x_30_0, x_3y_0, x_3z_0], dim=1))
        # x_2_1 = self.adapter_conv3xx(x_3)
        # x_2_1 = self.adapter_conv_3d_self_attention_3(x_2_1)

        # x_4 = self.maxpooling(x_2_1)
        # x_3_1 = self.adapter_conv4x(x_4)
        # x_4x_0 = self.adapter_conv4x(x_4)
        # x_3_1 = self.adapter_conv5(torch.cat([x_40_0, x_4x_0], dim=1))

        # x_4_1 = self.adapter_conv6(x_3_1)
        #
        # x_5_1 = self.up(x_4_1)
        # x_5_1 = self.adapter_conv7(x_5_1)
        #
        # x_6_1 = self.up(x_5_1)
        # x_6_1 = self.adapter_conv8(x_6_1)
        #
        # x_7_1 = self.up(x_6_1)
        # x_7_1 = self.adapter_conv9(x_7_1)

        dec3_airway = self.decoder5_airway(dec4, enc4)# + x_4_1 #128,12
        dec2_airway = self.decoder4_airway(dec3_airway, enc3)  # + x_2_1# + x_5_1 #64,24
        dec1_airway = self.decoder3_airway(dec2_airway, enc2)  # + x_1_1# + x_6_1# + x_1_1 # 32,48
        out_airway = self.decoder2_airway(dec1_airway, enc1)  # + x_0_1# + x_7_1# + x_0_1 # 16,96
        logits_airway = self.adapter_out_airway_av(out_airway)

        dec3 = self.decoder5(dec4, enc4) + dec3_airway + x_4_clone# + x_4_1#128,12
        dec2 = self.decoder4(dec3, enc3) + dec2_airway + x_3_clone# + x_5_1#64,24
        dec1 = self.decoder3(dec2, enc2) + dec1_airway + x_2_clone# + x_6_1# + x_1_1#32,48
        out = self.decoder2(dec1, enc1) + out_airway + x_1_clone# + x_7_1# + x_0_1#16,96

        logits = self.adapter_out_av(out)

        # print('1')
        return logits, logits_airway#dualpath
        # return logits  # 第一个版本
        # return logits_airway  # 第一个版本-附加实验-气管
        # return logits  # 第一个版本-附加实验-a/v
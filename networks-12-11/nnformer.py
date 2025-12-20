from einops import rearrange
from copy import deepcopy
# from nnformer.utilities.nd_softmax import softmax_helper
from torch import nn
import torch
import numpy as np
# from nnformer.network_architecture.initialization import InitWeights_He
# from nnformer.network_architecture.neural_network import SegmentationNetwork
import torch.nn.functional

import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from timm.models.layers import DropPath, to_3tuple, trunc_normal_


class ContiguousGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, grad_out):
        return grad_out.contiguous()


class Mlp(nn.Module):
    """ Multilayer perceptron."""

    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


def window_partition(x, window_size):
    B, S, H, W, C = x.shape
    x = x.view(B, S // window_size, window_size, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous().view(-1, window_size, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size, S, H, W):
    B = int(windows.shape[0] / (S * H * W / window_size / window_size / window_size))
    x = windows.view(B, S // window_size, H // window_size, W // window_size, window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous().view(B, S, H, W, -1)
    return x


class SwinTransformerBlock_kv(nn.Module):

    def __init__(self, dim, input_resolution, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        if min(self.input_resolution) <= self.window_size:
            # if window size is larger than input resolution, we don't partition windows
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention_kv(
            dim, window_size=to_3tuple(self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        # self.window_size=to_3tuple(self.window_size)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, mask_matrix, skip=None, x_up=None):

        B, L, C = x.shape
        S, H, W = self.input_resolution

        assert L == S * H * W, "input feature has wrong size"

        shortcut = x
        skip = self.norm1(skip)
        x_up = self.norm1(x_up)

        skip = skip.view(B, S, H, W, C)
        x_up = x_up.view(B, S, H, W, C)
        x = x.view(B, S, H, W, C)
        # pad feature maps to multiples of window size
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        pad_g = (self.window_size - S % self.window_size) % self.window_size

        skip = F.pad(skip, (0, 0, 0, pad_r, 0, pad_b, 0, pad_g))
        x_up = F.pad(x_up, (0, 0, 0, pad_r, 0, pad_b, 0, pad_g))
        _, Sp, Hp, Wp, _ = skip.shape

        # cyclic shift
        if self.shift_size > 0:
            skip = torch.roll(skip, shifts=(-self.shift_size, -self.shift_size, -self.shift_size), dims=(1, 2, 3))
            x_up = torch.roll(x_up, shifts=(-self.shift_size, -self.shift_size, -self.shift_size), dims=(1, 2, 3))
            attn_mask = mask_matrix
        else:
            skip = skip
            x_up = x_up
            attn_mask = None
        # partition windows
        skip = window_partition(skip, self.window_size)
        skip = skip.view(-1, self.window_size * self.window_size * self.window_size,
                         C)
        x_up = window_partition(x_up, self.window_size)
        x_up = x_up.view(-1, self.window_size * self.window_size * self.window_size,
                         C)
        attn_windows = self.attn(skip, x_up, mask=attn_mask, pos_embed=None)

        # merge windows
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, Sp, Hp, Wp)  # B H' W' C

        # reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size, self.shift_size), dims=(1, 2, 3))
        else:
            x = shifted_x

        if pad_r > 0 or pad_b > 0 or pad_g > 0:
            x = x[:, :S, :H, :W, :].contiguous()

        x = x.view(B, S * H * W, C)

        # FFN
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x


class WindowAttention_kv(nn.Module):

    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):

        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        # define a parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1) * (2 * window_size[2] - 1),
                        num_heads))

        # get pair-wise relative position index for each token inside the window
        coords_s = torch.arange(self.window_size[0])
        coords_h = torch.arange(self.window_size[1])
        coords_w = torch.arange(self.window_size[2])
        coords = torch.stack(torch.meshgrid([coords_s, coords_h, coords_w]))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 2] += self.window_size[2] - 1

        relative_coords[:, :, 0] *= 3 * self.window_size[1] - 1
        relative_coords[:, :, 1] *= 2 * self.window_size[1] - 1

        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.softmax = nn.Softmax(dim=-1)
        trunc_normal_(self.relative_position_bias_table, std=.02)

    def forward(self, skip, x_up, pos_embed=None, mask=None):

        B_, N, C = skip.shape

        kv = self.kv(skip)
        q = x_up

        kv = kv.reshape(B_, N, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4).contiguous()
        q = q.reshape(B_, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3).contiguous()
        k, v = kv[0], kv[1]
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1).contiguous())
        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1] * self.window_size[2],
            self.window_size[0] * self.window_size[1] * self.window_size[2], -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C).contiguous()
        if pos_embed is not None:
            x = x + pos_embed
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class WindowAttention(nn.Module):

    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):

        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        # define a parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1) * (2 * window_size[2] - 1),
                        num_heads))

        # get pair-wise relative position index for each token inside the window
        coords_s = torch.arange(self.window_size[0])
        coords_h = torch.arange(self.window_size[1])
        coords_w = torch.arange(self.window_size[2])
        coords = torch.stack(torch.meshgrid([coords_s, coords_h, coords_w]))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 2] += self.window_size[2] - 1

        relative_coords[:, :, 0] *= 3 * self.window_size[1] - 1
        relative_coords[:, :, 1] *= 2 * self.window_size[1] - 1

        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        trunc_normal_(self.relative_position_bias_table, std=.02)

        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None, pos_embed=None):

        B_, N, C = x.shape

        qkv = self.qkv(x)

        qkv = qkv.reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4).contiguous()
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1).contiguous())
        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1] * self.window_size[2],
            self.window_size[0] * self.window_size[1] * self.window_size[2], -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C).contiguous()
        if pos_embed is not None:
            x = x + pos_embed
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SwinTransformerBlock(nn.Module):

    def __init__(self, dim, input_resolution, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio

        if min(self.input_resolution) <= self.window_size:
            # if window size is larger than input resolution, we don't partition windows
            self.shift_size = 0
            self.window_size = min(self.input_resolution)

        assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"

        self.norm1 = norm_layer(dim)

        self.attn = WindowAttention(
            dim, window_size=to_3tuple(self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x, mask_matrix):

        B, L, C = x.shape
        S, H, W = self.input_resolution
        # print("Debug: L =", L, "S*H*W =", S * H * W, "S,H,W =", S, H, W, "x.shape =", x.shape)

        assert L == S * H * W, "input feature has wrong size"

        shortcut = x
        x = self.norm1(x)
        x = x.view(B, S, H, W, C)

        # pad feature maps to multiples of window size
        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        pad_g = (self.window_size - S % self.window_size) % self.window_size

        x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b, 0, pad_g))
        _, Sp, Hp, Wp, _ = x.shape

        # cyclic shift
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size, -self.shift_size), dims=(1, 2, 3))
            attn_mask = mask_matrix
        else:
            shifted_x = x
            attn_mask = None

        # partition windows
        x_windows = window_partition(shifted_x, self.window_size)  # nW*B, window_size, window_size, C
        x_windows = x_windows.view(-1, self.window_size * self.window_size * self.window_size,
                                   C)

        # W-MSA/SW-MSA
        attn_windows = self.attn(x_windows, mask=attn_mask, pos_embed=None)

        # merge windows
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, Sp, Hp, Wp)

        # reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size, self.shift_size), dims=(1, 2, 3))
        else:
            x = shifted_x

        if pad_r > 0 or pad_b > 0 or pad_g > 0:
            x = x[:, :S, :H, :W, :].contiguous()

        x = x.view(B, S * H * W, C)

        # FFN
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x


class PatchMerging(nn.Module):

    def __init__(self, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.reduction = nn.Conv3d(dim, dim * 2, kernel_size=3, stride=2, padding=1)

        self.norm = norm_layer(dim)

    def forward(self, x, S, H, W):
        B, L, C = x.shape
        assert L == H * W * S, "input feature has wrong size"
        x = x.view(B, S, H, W, C)

        x = F.gelu(x)
        x = self.norm(x)
        x = x.permute(0, 4, 1, 2, 3).contiguous()
        x = self.reduction(x)
        x = x.permute(0, 2, 3, 4, 1).contiguous().view(B, -1, 2 * C)

        return x


class Patch_Expanding(nn.Module):
    def __init__(self, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim

        self.norm = norm_layer(dim)
        self.up = nn.ConvTranspose3d(dim, dim // 2, 2, 2)

    def forward(self, x, S, H, W):
        B, L, C = x.shape
        assert L == H * W * S, "input feature has wrong size"

        x = x.view(B, S, H, W, C)

        x = self.norm(x)
        x = x.permute(0, 4, 1, 2, 3).contiguous()
        x = self.up(x)
        x = ContiguousGrad.apply(x)
        x = x.permute(0, 2, 3, 4, 1).contiguous().view(B, -1, C // 2)

        return x


class BasicLayer(nn.Module):

    def __init__(self,
                 dim,
                 input_resolution,
                 depth,
                 num_heads,
                 window_size=7,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 qk_scale=None,
                 drop=0.,
                 attn_drop=0.,
                 drop_path=0.,
                 norm_layer=nn.LayerNorm,
                 downsample=True
                 ):
        super().__init__()
        self.window_size = window_size
        self.shift_size = window_size // 2
        self.depth = depth
        # build blocks

        self.blocks = nn.ModuleList([
            SwinTransformerBlock(
                dim=dim,
                input_resolution=input_resolution,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=0 if (i % 2 == 0) else window_size // 2,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop,
                attn_drop=attn_drop,
                drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path, norm_layer=norm_layer)
            for i in range(depth)])

        # patch merging layer
        if downsample is not None:
            self.downsample = downsample(dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x, S, H, W):

        # calculate attention mask for SW-MSA
        Sp = int(np.ceil(S / self.window_size)) * self.window_size
        Hp = int(np.ceil(H / self.window_size)) * self.window_size
        Wp = int(np.ceil(W / self.window_size)) * self.window_size
        img_mask = torch.zeros((1, Sp, Hp, Wp, 1), device=x.device)  # 1 Hp Wp 1
        s_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        h_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        w_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        cnt = 0
        for s in s_slices:
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, s, h, w, :] = cnt
                    cnt += 1

        mask_windows = window_partition(img_mask, self.window_size)
        mask_windows = mask_windows.view(-1,
                                         self.window_size * self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        for blk in self.blocks:
            x = blk(x, attn_mask)
        if self.downsample is not None:
            x_down = self.downsample(x, S, H, W)
            Ws, Wh, Ww = (S + 1) // 2, (H + 1) // 2, (W + 1) // 2
            return x, S, H, W, x_down, Ws, Wh, Ww
        else:
            return x, S, H, W, x, S, H, W


class BasicLayer_up(nn.Module):

    def __init__(self,
                 dim,
                 input_resolution,
                 depth,
                 num_heads,
                 window_size=7,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 qk_scale=None,
                 drop=0.,
                 attn_drop=0.,
                 drop_path=0.,
                 norm_layer=nn.LayerNorm,
                 upsample=True
                 ):
        super().__init__()
        self.window_size = window_size
        self.shift_size = window_size // 2
        self.depth = depth

        # build blocks
        self.blocks = nn.ModuleList()
        self.blocks.append(
            SwinTransformerBlock_kv(
                dim=dim,
                input_resolution=input_resolution,
                num_heads=num_heads,
                window_size=window_size,
                shift_size=0,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop,
                attn_drop=attn_drop,
                drop_path=drop_path[0] if isinstance(drop_path, list) else drop_path, norm_layer=norm_layer)
        )
        for i in range(depth - 1):
            self.blocks.append(
                SwinTransformerBlock(
                    dim=dim,
                    input_resolution=input_resolution,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=window_size // 2,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=drop_path[i + 1] if isinstance(drop_path, list) else drop_path, norm_layer=norm_layer)
            )

        self.Upsample = upsample(dim=2 * dim, norm_layer=norm_layer)

    def forward(self, x, skip, S, H, W):

        x_up = self.Upsample(x, S, H, W)

        x = x_up + skip
        S, H, W = S * 2, H * 2, W * 2
        # calculate attention mask for SW-MSA
        Sp = int(np.ceil(S / self.window_size)) * self.window_size
        Hp = int(np.ceil(H / self.window_size)) * self.window_size
        Wp = int(np.ceil(W / self.window_size)) * self.window_size
        img_mask = torch.zeros((1, Sp, Hp, Wp, 1), device=x.device)  # 1 Hp Wp 1
        s_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        h_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        w_slices = (slice(0, -self.window_size),
                    slice(-self.window_size, -self.shift_size),
                    slice(-self.shift_size, None))
        cnt = 0
        for s in s_slices:
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, s, h, w, :] = cnt
                    cnt += 1

        mask_windows = window_partition(img_mask, self.window_size)  # nW, window_size, window_size, 1
        mask_windows = mask_windows.view(-1,
                                         self.window_size * self.window_size * self.window_size)  # 3d��3��winds�˻�����Ŀ�Ǻܴ�ģ�����winds����̫��
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))

        x = self.blocks[0](x, attn_mask, skip=skip, x_up=x_up)
        for i in range(self.depth - 1):
            x = self.blocks[i + 1](x, attn_mask)

        return x, S, H, W


class project(nn.Module):
    def __init__(self, in_dim, out_dim, stride, padding, activate, norm, last=False):
        super().__init__()
        self.out_dim = out_dim
        self.conv1 = nn.Conv3d(in_dim, out_dim, kernel_size=3, stride=stride, padding=padding)
        self.conv2 = nn.Conv3d(out_dim, out_dim, kernel_size=3, stride=1, padding=1)
        self.activate = activate()
        self.norm1 = norm(out_dim)
        self.last = last
        if not last:
            self.norm2 = norm(out_dim)

    def forward(self, x):
        x = self.conv1(x)
        x = self.activate(x)
        # norm1
        Ws, Wh, Ww = x.size(2), x.size(3), x.size(4)
        x = x.flatten(2).transpose(1, 2).contiguous()
        x = self.norm1(x)
        x = x.transpose(1, 2).contiguous().view(-1, self.out_dim, Ws, Wh, Ww)

        x = self.conv2(x)
        if not self.last:
            x = self.activate(x)
            # norm2
            Ws, Wh, Ww = x.size(2), x.size(3), x.size(4)
            x = x.flatten(2).transpose(1, 2).contiguous()
            x = self.norm2(x)
            x = x.transpose(1, 2).contiguous().view(-1, self.out_dim, Ws, Wh, Ww)
        return x


# class PatchEmbed(nn.Module): #--------改R1之前的版本
#
#     def __init__(self, patch_size=4, in_chans=4, embed_dim=96, norm_layer=None):
#         super().__init__()
#         patch_size = to_3tuple(patch_size)
#         self.patch_size = patch_size
#
#         self.in_chans = in_chans
#         self.embed_dim = embed_dim
#         stride1 = [patch_size[0] // 2, patch_size[1] // 2, patch_size[2] // 2]
#         stride2 = [patch_size[0] // 2, patch_size[1] // 2, patch_size[2] // 2]
#         self.proj1 = project(in_chans, embed_dim // 2, stride1, 1, nn.GELU, nn.LayerNorm, False)
#         self.proj2 = project(embed_dim // 2, embed_dim, stride2, 1, nn.GELU, nn.LayerNorm, True)
#         if norm_layer is not None:
#             self.norm = norm_layer(embed_dim)
#         else:
#             self.norm = None
#
#     def forward(self, x):
#         """Forward function."""
#         # padding
#         _, _, S, H, W = x.size()
#         if W % self.patch_size[2] != 0:
#             x = F.pad(x, (0, self.patch_size[2] - W % self.patch_size[2]))
#         if H % self.patch_size[1] != 0:
#             x = F.pad(x, (0, 0, 0, self.patch_size[1] - H % self.patch_size[1]))
#         if S % self.patch_size[0] != 0:
#             x = F.pad(x, (0, 0, 0, 0, 0, self.patch_size[0] - S % self.patch_size[0]))
#         x = self.proj1(x)  # B C Ws Wh Ww
#         x = self.proj2(x)  # B C Ws Wh Ww
#         if self.norm is not None:
#             Ws, Wh, Ww = x.size(2), x.size(3), x.size(4)
#             x = x.flatten(2).transpose(1, 2).contiguous()
#             x = self.norm(x)
#             x = x.transpose(1, 2).contiguous().view(-1, self.embed_dim, Ws, Wh, Ww)
#
#         return x

class PatchEmbed(nn.Module):#--------改R1的版本
    def __init__(self, patch_size=[2,4,4], in_chans=1, embed_dim=192, norm_layer=None):
        super().__init__()
        self.proj = nn.Conv3d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        self.norm = norm_layer(embed_dim) if norm_layer else None

    def forward(self, x):
        x = self.proj(x)  # 下采样
        if self.norm:
            B, C, D, H, W = x.shape
            x = x.flatten(2).transpose(1,2)  # [B, L, C]
            x = self.norm(x)
            x = x.transpose(1,2).view(B, C, D, H, W)
        return x



class Encoder(nn.Module):

    def __init__(self,
                 pretrain_img_size=224,
                 patch_size=4,
                 in_chans=1,
                 embed_dim=96,
                 depths=[2, 2, 2, 2],
                 num_heads=[4, 8, 16, 32],
                 window_size=7,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 qk_scale=None,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.2,
                 norm_layer=nn.LayerNorm,
                 patch_norm=True,
                 out_indices=(0, 1, 2, 3)
                 ):
        super().__init__()

        self.pretrain_img_size = pretrain_img_size

        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.patch_norm = patch_norm
        self.out_indices = out_indices

        # split image into non-overlapping patches
        self.patch_embed = PatchEmbed(
            patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)

        self.pos_drop = nn.Dropout(p=drop_rate)

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule

        # build layers
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer = BasicLayer(
                dim=int(embed_dim * 2 ** i_layer),
                input_resolution=(
                    pretrain_img_size[0] // patch_size[0] // 2 ** i_layer,
                    pretrain_img_size[1] // patch_size[1] // 2 ** i_layer,
                    pretrain_img_size[2] // patch_size[2] // 2 ** i_layer),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size[i_layer],
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(
                    depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                downsample=PatchMerging
                if (i_layer < self.num_layers - 1) else None
            )
            self.layers.append(layer)

        num_features = [int(embed_dim * 2 ** i) for i in range(self.num_layers)]
        self.num_features = num_features

        # add a norm layer for each output
        for i_layer in out_indices:
            layer = norm_layer(num_features[i_layer])
            layer_name = f'norm{i_layer}'
            self.add_module(layer_name, layer)

    def forward(self, x):
        """Forward function."""
        # print("Input shape:", x.shape)
        x = self.patch_embed(x)
        # print("After patch embed:", x.shape)  # (B, L, embedding_dim)
        # x = self.patch_embed(x)
        down = []

        Ws, Wh, Ww = x.size(2), x.size(3), x.size(4)

        x = x.flatten(2).transpose(1, 2).contiguous()
        x = self.pos_drop(x)

        for i in range(self.num_layers):
            layer = self.layers[i]
            x_out, S, H, W, x, Ws, Wh, Ww = layer(x, Ws, Wh, Ww)
            if i in self.out_indices:
                norm_layer = getattr(self, f'norm{i}')
                x_out = norm_layer(x_out)

                out = x_out.view(-1, S, H, W, self.num_features[i]).permute(0, 4, 1, 2, 3).contiguous()

                down.append(out)
        return down


class Decoder(nn.Module):
    def __init__(self,
                 pretrain_img_size,
                 embed_dim,
                 patch_size=4,
                 depths=[2, 2, 2],
                 num_heads=[24, 12, 6],
                 window_size=4,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 qk_scale=None,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.2,
                 norm_layer=nn.LayerNorm
                 ):
        super().__init__()

        self.num_layers = len(depths)
        self.pos_drop = nn.Dropout(p=drop_rate)

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule

        # build layers
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers)[::-1]:
            layer = BasicLayer_up(
                dim=int(embed_dim * 2 ** (len(depths) - i_layer - 1)),
                input_resolution=(
                    pretrain_img_size[0] // patch_size[0] // 2 ** (len(depths) - i_layer - 1),
                    pretrain_img_size[1] // patch_size[1] // 2 ** (len(depths) - i_layer - 1),
                    pretrain_img_size[2] // patch_size[2] // 2 ** (len(depths) - i_layer - 1)),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size[i_layer],
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(
                    depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                upsample=Patch_Expanding
            )
            self.layers.append(layer)
        self.num_features = [int(embed_dim * 2 ** i) for i in range(self.num_layers)]

    def forward(self, x, skips):

        outs = []
        S, H, W = x.size(2), x.size(3), x.size(4)
        x = x.flatten(2).transpose(1, 2).contiguous()
        for index, i in enumerate(skips):
            i = i.flatten(2).transpose(1, 2).contiguous()
            skips[index] = i
        x = self.pos_drop(x)

        for i in range(self.num_layers)[::-1]:
            layer = self.layers[i]

            x, S, H, W, = layer(x, skips[i], S, H, W)
            out = x.view(-1, S, H, W, self.num_features[i])
            outs.append(out)
        return outs

class Decoder_dualpath(nn.Module):
    def __init__(self,
                 pretrain_img_size,
                 embed_dim,
                 patch_size=4,
                 depths=[2, 2, 2],
                 num_heads=[24, 12, 6],
                 window_size=4,
                 mlp_ratio=4.,
                 qkv_bias=True,
                 qk_scale=None,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.2,
                 norm_layer=nn.LayerNorm
                 ):
        super().__init__()

        self.num_layers = len(depths)
        self.pos_drop = nn.Dropout(p=drop_rate)

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule

        # build layers
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers)[::-1]:
            layer = BasicLayer_up(
                dim=int(embed_dim * 2 ** (len(depths) - i_layer - 1)),
                input_resolution=(
                    pretrain_img_size[0] // patch_size[0] // 2 ** (len(depths) - i_layer - 1),
                    pretrain_img_size[1] // patch_size[1] // 2 ** (len(depths) - i_layer - 1),
                    pretrain_img_size[2] // patch_size[2] // 2 ** (len(depths) - i_layer - 1)),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size[i_layer],
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[sum(
                    depths[:i_layer]):sum(depths[:i_layer + 1])],
                norm_layer=norm_layer,
                upsample=Patch_Expanding
            )
            self.layers.append(layer)
        self.num_features = [int(embed_dim * 2 ** i) for i in range(self.num_layers)]

    def forward(self, x, skips):

        outs = []
        S, H, W = x.size(2), x.size(3), x.size(4)
        x = x.flatten(2).transpose(1, 2).contiguous()
        for index, i in enumerate(skips):
            i = i.flatten(2).transpose(1, 2).contiguous()
            skips[index] = i
        x = self.pos_drop(x)

        for i in range(self.num_layers)[::-1]:
            layer = self.layers[i]

            x, S, H, W, = layer(x, skips[i], S, H, W)
            out = x.view(-1, S, H, W, self.num_features[i])
            outs.append(out)
        return outs

class final_patch_expanding(nn.Module):
    def __init__(self, dim, num_class, patch_size):
        super().__init__()
        self.up = nn.ConvTranspose3d(dim, num_class, patch_size, patch_size)

    def forward(self, x):
        x = x.permute(0, 4, 1, 2, 3).contiguous()
        x = self.up(x)

        return x


class nnFormer(nn.Module):

    def __init__(self, crop_size=[96, 96, 96],
                 embedding_dim=192,
                 input_channels=1,
                 num_classes=3,
                 conv_op=nn.Conv3d,
                 depths=[2, 2, 2, 2],
                 num_heads=[6, 12, 12, 12],
                 patch_size=[4, 4, 4],
                 window_size=[4, 4, 8, 4],
                 deep_supervision=True):

        super(nnFormer, self).__init__()

        self._deep_supervision = deep_supervision
        self.do_ds = deep_supervision
        self.num_classes = num_classes
        self.conv_op = conv_op

        self.upscale_logits_ops = []

        self.upscale_logits_ops.append(lambda x: x)

        embed_dim = embedding_dim
        depths = depths
        num_heads = num_heads
        patch_size = patch_size
        window_size = window_size
        self.model_down = Encoder(pretrain_img_size=crop_size, window_size=window_size, embed_dim=embed_dim,
                                  patch_size=patch_size, depths=depths, num_heads=num_heads, in_chans=input_channels)
        self.decoder = Decoder(pretrain_img_size=crop_size, embed_dim=embed_dim, window_size=window_size[::-1][1:],
                               patch_size=patch_size, num_heads=num_heads[::-1][:-1], depths=depths[::-1][1:])

        self.final = []
        if self.do_ds:

            for i in range(len(depths) - 1):
                self.final.append(final_patch_expanding(embed_dim * 2 ** i, num_classes, patch_size=patch_size))

        else:
            self.final.append(final_patch_expanding(embed_dim, num_classes, patch_size=patch_size))

        self.final = nn.ModuleList(self.final)

    def forward(self, x):

        seg_outputs = []
        skips = self.model_down(x)
        neck = skips[-1]

        out = self.decoder(neck, skips)

        if self.do_ds:
            for i in range(len(out)):
                seg_outputs.append(self.final[-(i + 1)](out[i]))
            # print(seg_outputs[::-1])
            # print(seg_outputs[2])
            return seg_outputs[2]
        else:
            seg_outputs.append(self.final[0](out[-1]))
            return seg_outputs[-1]

# class nnFormer_new(nn.Module): #--------改R1之前的版本
#
#     def __init__(self, crop_size=[96, 96, 96],
#                  embedding_dim=192,
#                  input_channels=1,
#                  num_classes=2,
#                  conv_op=nn.Conv3d,
#                  depths=[2, 2, 2, 2],
#                  num_heads=[6, 12, 12, 12],
#                  patch_size=[4, 4, 4],
#                  window_size=[4, 4, 8, 4],
#                  deep_supervision=False):
#
#         super(nnFormer_new, self).__init__()
#
#         self._deep_supervision = deep_supervision
#         self.do_ds = deep_supervision
#         self.num_classes = num_classes
#         self.conv_op = conv_op
#
#         self.upscale_logits_ops = []
#
#         self.upscale_logits_ops.append(lambda x: x)
#
#         embed_dim = embedding_dim
#         depths = depths
#         num_heads = num_heads
#         patch_size = patch_size
#         window_size = window_size
#         self.model_down = Encoder(pretrain_img_size=crop_size, window_size=window_size, embed_dim=embed_dim,
#                                   patch_size=patch_size, depths=depths, num_heads=num_heads, in_chans=input_channels)
#         self.decoder = Decoder(pretrain_img_size=crop_size, embed_dim=embed_dim, window_size=window_size[::-1][1:],
#                                patch_size=patch_size, num_heads=num_heads[::-1][:-1], depths=depths[::-1][1:])
#
#         self.final = []
#         if self.do_ds:
#
#             for i in range(len(depths) - 1):
#                 self.final.append(final_patch_expanding(embed_dim * 2 ** i, num_classes, patch_size=patch_size))
#
#         else:
#             self.final.append(final_patch_expanding(embed_dim, num_classes, patch_size=patch_size))
#
#         self.final = nn.ModuleList(self.final)
#
#     def forward(self, x):
#
#         seg_outputs = []
#         skips = self.model_down(x)
#         neck = skips[-1]
#
#         out = self.decoder(neck, skips)
#
#         if self.do_ds:
#             for i in range(len(out)):
#                 seg_outputs.append(self.final[-(i + 1)](out[i]))
#             # print(seg_outputs[::-1])
#             # print(seg_outputs[2])
#             return seg_outputs[2]
#         else:
#             seg_outputs.append(self.final[0](out[-1]))
#             return seg_outputs[-1]

# class nnFormer_new(nn.Module): #--------改R1的版本
#
#     def __init__(self, crop_size=[64, 128, 128],
#                  embedding_dim=192,
#                  input_channels=1,
#                  num_classes=2,
#                  conv_op=nn.Conv3d,
#                  depths=[2, 2, 2, 2],
#                  num_heads=[6, 12, 24, 48],
#                  patch_size=[2, 4, 4],
#                  window_size=[4, 4, 8, 4],
#                  deep_supervision=True):
#
#         super(nnFormer_new, self).__init__()
#
#         self._deep_supervision = deep_supervision
#         self.do_ds = deep_supervision
#         self.num_classes = num_classes
#         self.conv_op = conv_op
#
#         self.upscale_logits_ops = []
#
#         self.upscale_logits_ops.append(lambda x: x)
#
#         embed_dim = embedding_dim
#         depths = depths
#         num_heads = num_heads
#         patch_size = patch_size
#         window_size = window_size
#         self.model_down = Encoder(pretrain_img_size=crop_size, window_size=window_size, embed_dim=embed_dim,
#                                   patch_size=patch_size, depths=depths, num_heads=num_heads, in_chans=input_channels)
#         self.decoder = Decoder(pretrain_img_size=crop_size, embed_dim=embed_dim, window_size=window_size[::-1][1:],
#                                patch_size=patch_size, num_heads=num_heads[::-1][:-1], depths=depths[::-1][1:])
#
#         self.final = []
#         if self.do_ds:
#
#             for i in range(len(depths) - 1):
#                 self.final.append(final_patch_expanding(embed_dim * 2 ** i, num_classes, patch_size=patch_size))
#
#         else:
#             self.final.append(final_patch_expanding(embed_dim, num_classes, patch_size=patch_size))
#
#         self.final = nn.ModuleList(self.final)
#
#     def forward(self, x):
#
#         seg_outputs = []
#         skips = self.model_down(x)
#         neck = skips[-1]
#
#         out = self.decoder(neck, skips)
#
#         if self.do_ds:
#             for i in range(len(out)):
#                 seg_outputs.append(self.final[-(i + 1)](out[i]))
#             # print(seg_outputs[::-1])
#             # print(seg_outputs[2])
#             return seg_outputs[2]
#         else:
#             seg_outputs.append(self.final[0](out[-1]))
#             return seg_outputs[-1]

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

# class nnFormer_new(nn.Module): #--------改R1的版本，我们的方法在其他baseline的结果
#
#     def __init__(self, crop_size=[96, 96, 96],
#                  embedding_dim=192,
#                  input_channels=1,
#                  num_classes=2,
#                  conv_op=nn.Conv3d,
#                  depths=[2, 2, 2, 2],
#                  num_heads=[6, 12, 24, 48],
#                  patch_size=[3, 3, 3],
#                  window_size=[4, 4, 8, 4],
#                  deep_supervision=False,
#                  device: str = "cuda:0",):
#
#         super(nnFormer_new, self).__init__()
#
#         # ------------------------------Ours
#         self.device = device
#         self.adapter_conv00 = EncoderConv(in_ch=1, out_ch=16)
#         self.adapter_conv0x = DCN_Conv(in_ch=1, out_ch=16, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True,
#                                        device=self.device)
#         self.adapter_conv0y = DCN_Conv(in_ch=1, out_ch=16, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True,
#                                        device=self.device)
#         self.adapter_conv0z = DCN_Conv(in_ch=1, out_ch=16, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True,
#                                        device=self.device)
#         self.adapter_conv1 = EncoderConv(4 * 16, 16)
#
#         self.adapter_conv = nn.Conv3d(16, 2, 3, padding=1)
#
#
#         self.maxpooling = nn.MaxPool3d(2)
#         self.adapter_conv2xx = EncoderConv(in_ch=16, out_ch=16 * 1)
#         self.adapter_conv3xx = EncoderConv(in_ch=16, out_ch=16 * 2)
#         self.adapter_conv4xx = EncoderConv(in_ch=16 * 2, out_ch=16 * 2)
#         self.adapter_conv5xx = EncoderConv(in_ch=16 * 2, out_ch=16 * 2)
#         self.adapter_conv6xx = EncoderConv(in_ch=16 * 2, out_ch=16 * 48)
#         self.adapter_conv7xx = EncoderConv(in_ch=16 * 48 * 2, out_ch=16 * 48)
#
#         self.adapter_match_conv = nn.Conv3d(16 * 2, 16 * 2, kernel_size=5, stride=1, padding=0)
#         self.adapter_match_conv_2 = nn.Conv3d(768 + 32, 768, kernel_size=3, stride=1, padding=1)
#         # ------------------------------Ours
#
#
#         self._deep_supervision = deep_supervision
#         self.do_ds = deep_supervision
#         self.num_classes = num_classes
#         self.conv_op = conv_op
#
#         self.upscale_logits_ops = []
#
#         self.upscale_logits_ops.append(lambda x: x)
#
#         embed_dim = embedding_dim
#         depths = depths
#         num_heads = num_heads
#         patch_size = patch_size
#         window_size = window_size
#         self.model_down = Encoder(pretrain_img_size=crop_size, window_size=window_size, embed_dim=embed_dim,
#                                   patch_size=patch_size, depths=depths, num_heads=num_heads, in_chans=input_channels)
#         self.decoder = Decoder(pretrain_img_size=crop_size, embed_dim=embed_dim, window_size=window_size[::-1][1:],
#                                patch_size=patch_size, num_heads=num_heads[::-1][:-1], depths=depths[::-1][1:])
#
#         self.final = []
#         if self.do_ds:
#
#             for i in range(len(depths) - 1):
#                 self.final.append(final_patch_expanding(embed_dim * 2 ** i, num_classes, patch_size=patch_size))
#
#         else:
#             self.final.append(final_patch_expanding(embed_dim, num_classes, patch_size=patch_size))
#
#         self.final = nn.ModuleList(self.final)
#
#     def forward(self, x):
#
#         seg_outputs = []
#         skips = self.model_down(x)
#         neck = skips[-1]
#
#         # ------------------------Ours
#         x_00_0 = self.adapter_conv00(x)
#         x_0x_0 = self.adapter_conv0x(x)
#         x_0y_0 = self.adapter_conv0y(x)
#         x_0z_0 = self.adapter_conv0z(x)
#         x_0_1 = self.adapter_conv1(torch.cat([x_0x_0, x_0y_0, x_0z_0, x_00_0], dim=1))
#
#         x_2 = self.maxpooling(x_0_1)
#         x_1_1 = self.adapter_conv2xx(x_2)
#
#         x_3 = self.maxpooling(x_1_1)
#         x_2_1 = self.adapter_conv3xx(x_3)
#
#         x_4 = self.maxpooling(x_2_1)
#         x_3_1 = self.adapter_conv4xx(x_4)
#
#         x_5 = self.adapter_match_conv(x_3_1)
#         # x_4_1 = self.adapter_conv5xx(x_5)
#         #
#         # x_6 = self.maxpooling(x_4_1)
#         # x_5_1 = self.adapter_conv6xx(x_6)
#         # #------------------------Ours
#         skips[2] = self.adapter_match_conv_2(torch.cat((x_5,skips[2]), dim=1))
#
#         out = self.decoder(neck, skips)
#
#         if self.do_ds:
#             for i in range(len(out)):
#                 seg_outputs.append(self.final[-(i + 1)](out[i]))
#             # print(seg_outputs[::-1])
#             # print(seg_outputs[2])
#             return seg_outputs[2]
#         else:
#             seg_outputs.append(self.final[0](out[-1]))
#             return seg_outputs[-1]

# class nnFormer_new(nn.Module): #--------改R1的版本，我们的方法在其他baseline的结果
#
#     def __init__(self, crop_size=[96, 96, 96],
#                  embedding_dim=192,
#                  input_channels=1,
#                  num_classes=2,
#                  conv_op=nn.Conv3d,
#                  depths=[2, 2, 2, 2],
#                  num_heads=[6, 12, 24, 48],
#                  patch_size=[3, 3, 3],
#                  window_size=[4, 4, 8, 4],
#                  deep_supervision=False,
#                  device: str = "cuda:0",):
#
#         super(nnFormer_new, self).__init__()
#
#         # ------------------------------Ours
#         self.device = device
#         self.adapter_conv00 = EncoderConv(in_ch=1, out_ch=16)
#         self.adapter_conv0x = DCN_Conv(in_ch=1, out_ch=16, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True,
#                                        device=self.device)
#         self.adapter_conv0y = DCN_Conv(in_ch=1, out_ch=16, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True,
#                                        device=self.device)
#         self.adapter_conv0z = DCN_Conv(in_ch=1, out_ch=16, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True,
#                                        device=self.device)
#         self.adapter_conv1 = EncoderConv(4 * 16, 16)
#
#         self.adapter_conv = nn.Conv3d(16, 2, 3, padding=1)
#
#
#         self.maxpooling = nn.MaxPool3d(2)
#         self.adapter_conv2xx = EncoderConv(in_ch=16, out_ch=16 * 1)
#         self.adapter_conv3xx = EncoderConv(in_ch=16, out_ch=16 * 2)
#         self.adapter_conv4xx = EncoderConv(in_ch=16 * 2, out_ch=16 * 2)
#         self.adapter_conv5xx = EncoderConv(in_ch=16 * 2, out_ch=16 * 2)
#         self.adapter_conv6xx = EncoderConv(in_ch=16 * 2, out_ch=16 * 48)
#         self.adapter_conv7xx = EncoderConv(in_ch=16 * 48 * 2, out_ch=16 * 48)
#
#         self.adapter_match_conv = nn.Conv3d(16 * 2, 16 * 2, kernel_size=5, stride=1, padding=0)
#         self.adapter_match_conv_2 = nn.Conv3d(768 + 32, 768, kernel_size=3, stride=1, padding=1)
#         # ------------------------------Ours
#
#
#         self._deep_supervision = deep_supervision
#         self.do_ds = deep_supervision
#         self.num_classes = num_classes
#         self.conv_op = conv_op
#
#         self.upscale_logits_ops = []
#
#         self.upscale_logits_ops.append(lambda x: x)
#
#         embed_dim = embedding_dim
#         depths = depths
#         num_heads = num_heads
#         patch_size = patch_size
#         window_size = window_size
#         self.model_down = Encoder(pretrain_img_size=crop_size, window_size=window_size, embed_dim=embed_dim,
#                                   patch_size=patch_size, depths=depths, num_heads=num_heads, in_chans=input_channels)
#         self.decoder = Decoder(pretrain_img_size=crop_size, embed_dim=embed_dim, window_size=window_size[::-1][1:],
#                                patch_size=patch_size, num_heads=num_heads[::-1][:-1], depths=depths[::-1][1:])
#
#         self.final = []
#         if self.do_ds:
#
#             for i in range(len(depths) - 1):
#                 self.final.append(final_patch_expanding(embed_dim * 2 ** i, num_classes, patch_size=patch_size))
#
#         else:
#             self.final.append(final_patch_expanding(embed_dim, num_classes, patch_size=patch_size))
#
#         self.final = nn.ModuleList(self.final)
#
#     def forward(self, x):
#
#         seg_outputs = []
#         skips = self.model_down(x)
#         neck = skips[-1]
#
#         # ------------------------Ours
#         x_00_0 = self.adapter_conv00(x)
#         x_0x_0 = self.adapter_conv0x(x)
#         x_0y_0 = self.adapter_conv0y(x)
#         x_0z_0 = self.adapter_conv0z(x)
#         x_0_1 = self.adapter_conv1(torch.cat([x_0x_0, x_0y_0, x_0z_0, x_00_0], dim=1))
#
#         x_2 = self.maxpooling(x_0_1)
#         x_1_1 = self.adapter_conv2xx(x_2)
#
#         x_3 = self.maxpooling(x_1_1)
#         x_2_1 = self.adapter_conv3xx(x_3)
#
#         x_4 = self.maxpooling(x_2_1)
#         x_3_1 = self.adapter_conv4xx(x_4)
#
#         x_5 = self.adapter_match_conv(x_3_1)
#         # x_4_1 = self.adapter_conv5xx(x_5)
#         #
#         # x_6 = self.maxpooling(x_4_1)
#         # x_5_1 = self.adapter_conv6xx(x_6)
#         # #------------------------Ours
#         skips[2] = self.adapter_match_conv_2(torch.cat((x_5,skips[2]), dim=1))
#
#         out = self.decoder(neck, skips)
#
#         if self.do_ds:
#             for i in range(len(out)):
#                 seg_outputs.append(self.final[-(i + 1)](out[i]))
#             # print(seg_outputs[::-1])
#             # print(seg_outputs[2])
#             return seg_outputs[2]
#         else:
#             seg_outputs.append(self.final[0](out[-1]))
#             return seg_outputs[-1]

# class nnFormer_new(nn.Module): #--------改R1的版本，我们的方法在其他baseline的结果
#
#     def __init__(self, crop_size=[96, 96, 96],
#                  embedding_dim=192,
#                  input_channels=1,
#                  num_classes=2,
#                  conv_op=nn.Conv3d,
#                  depths=[2, 2, 2, 2],
#                  num_heads=[6, 12, 24, 48],
#                  patch_size=[3, 3, 3],
#                  window_size=[4, 4, 8, 4],
#                  deep_supervision=False,
#                  device: str = "cuda:0",):
#
#         super(nnFormer_new, self).__init__()
#
#         # ------------------------------Ours
#         self.device = device
#         self.adapter_conv00 = EncoderConv(in_ch=1, out_ch=16)
#         self.adapter_conv0x = DCN_Conv(in_ch=1, out_ch=16, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True,
#                                        device=self.device)
#         self.adapter_conv0y = DCN_Conv(in_ch=1, out_ch=16, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True,
#                                        device=self.device)
#         self.adapter_conv0z = DCN_Conv(in_ch=1, out_ch=16, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True,
#                                        device=self.device)
#         self.adapter_conv1 = EncoderConv(4 * 16, 16)
#
#         self.adapter_conv = nn.Conv3d(16, 2, 3, padding=1)
#
#
#         self.maxpooling = nn.MaxPool3d(2)
#         self.adapter_conv2xx = EncoderConv(in_ch=16, out_ch=16 * 1)
#         self.adapter_conv3xx = EncoderConv(in_ch=16, out_ch=16 * 2)
#         self.adapter_conv4xx = EncoderConv(in_ch=16 * 2, out_ch=16 * 2)
#         self.adapter_conv5xx = EncoderConv(in_ch=16 * 2, out_ch=16 * 2)
#         self.adapter_conv6xx = EncoderConv(in_ch=16 * 2, out_ch=16 * 48)
#         self.adapter_conv7xx = EncoderConv(in_ch=16 * 48 * 2, out_ch=16 * 48)
#
#         self.adapter_match_conv = nn.Conv3d(16 * 2, 16 * 2, kernel_size=5, stride=1, padding=0)
#         self.adapter_match_conv_2 = nn.Conv3d(768 + 32, 768, kernel_size=3, stride=1, padding=1)
#         # ------------------------------Ours
#
#
#         self._deep_supervision = deep_supervision
#         self.do_ds = deep_supervision
#         self.num_classes = num_classes
#         self.conv_op = conv_op
#
#         self.upscale_logits_ops = []
#
#         self.upscale_logits_ops.append(lambda x: x)
#
#         embed_dim = embedding_dim
#         depths = depths
#         num_heads = num_heads
#         patch_size = patch_size
#         window_size = window_size
#         self.model_down = Encoder(pretrain_img_size=crop_size, window_size=window_size, embed_dim=embed_dim,
#                                   patch_size=patch_size, depths=depths, num_heads=num_heads, in_chans=input_channels)
#         self.decoder = Decoder(pretrain_img_size=crop_size, embed_dim=embed_dim, window_size=window_size[::-1][1:],
#                                patch_size=patch_size, num_heads=num_heads[::-1][:-1], depths=depths[::-1][1:])
#
#         self.final = []
#         if self.do_ds:
#
#             for i in range(len(depths) - 1):
#                 self.final.append(final_patch_expanding(embed_dim * 2 ** i, num_classes, patch_size=patch_size))
#
#         else:
#             self.final.append(final_patch_expanding(embed_dim, num_classes, patch_size=patch_size))
#
#         self.final = nn.ModuleList(self.final)
#
#     def forward(self, x):
#
#         seg_outputs = []
#         skips = self.model_down(x)
#         neck = skips[-1]
#
#         # ------------------------Ours
#         x_00_0 = self.adapter_conv00(x)
#         x_0x_0 = self.adapter_conv0x(x)
#         x_0y_0 = self.adapter_conv0y(x)
#         x_0z_0 = self.adapter_conv0z(x)
#         x_0_1 = self.adapter_conv1(torch.cat([x_0x_0, x_0y_0, x_0z_0, x_00_0], dim=1))
#
#         x_2 = self.maxpooling(x_0_1)
#         x_1_1 = self.adapter_conv2xx(x_2)
#
#         x_3 = self.maxpooling(x_1_1)
#         x_2_1 = self.adapter_conv3xx(x_3)
#
#         x_4 = self.maxpooling(x_2_1)
#         x_3_1 = self.adapter_conv4xx(x_4)
#
#         x_5 = self.adapter_match_conv(x_3_1)
#         # x_4_1 = self.adapter_conv5xx(x_5)
#         #
#         # x_6 = self.maxpooling(x_4_1)
#         # x_5_1 = self.adapter_conv6xx(x_6)
#         # #------------------------Ours
#         skips[2] = self.adapter_match_conv_2(torch.cat((x_5,skips[2]), dim=1))
#
#         out = self.decoder(neck, skips)
#
#         if self.do_ds:
#             for i in range(len(out)):
#                 seg_outputs.append(self.final[-(i + 1)](out[i]))
#             # print(seg_outputs[::-1])
#             # print(seg_outputs[2])
#             return seg_outputs[2]
#         else:
#             seg_outputs.append(self.final[0](out[-1]))
#             return seg_outputs[-1]

# class nnFormer_new(nn.Module): #--------改R1的版本，我们的方法在其他baseline的结果
#
#     def __init__(self, crop_size=[96, 96, 96],
#                  embedding_dim=192,
#                  input_channels=1,
#                  num_classes=2,
#                  conv_op=nn.Conv3d,
#                  depths=[2, 2, 2, 2],
#                  num_heads=[6, 12, 24, 48],
#                  patch_size=[3, 3, 3],
#                  window_size=[4, 4, 8, 4],
#                  deep_supervision=False,
#                  device: str = "cuda:0",):
#
#         super(nnFormer_new, self).__init__()
#
#         # ------------------------------Ours
#         self.device = device
#         self.adapter_conv00 = EncoderConv(in_ch=1, out_ch=16)
#         self.adapter_conv0x = DCN_Conv(in_ch=1, out_ch=16, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True,
#                                        device=self.device)
#         self.adapter_conv0y = DCN_Conv(in_ch=1, out_ch=16, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True,
#                                        device=self.device)
#         self.adapter_conv0z = DCN_Conv(in_ch=1, out_ch=16, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True,
#                                        device=self.device)
#         self.adapter_conv1 = EncoderConv(4 * 16, 16)
#
#         self.adapter_conv = nn.Conv3d(16, 2, 3, padding=1)
#
#
#         self.maxpooling = nn.MaxPool3d(2)
#         self.adapter_conv2xx = EncoderConv(in_ch=16, out_ch=16 * 1)
#         self.adapter_conv3xx = EncoderConv(in_ch=16, out_ch=16 * 2)
#         self.adapter_conv4xx = EncoderConv(in_ch=16 * 2, out_ch=16 * 2)
#         self.adapter_conv5xx = EncoderConv(in_ch=16 * 2, out_ch=16 * 2)
#         self.adapter_conv6xx = EncoderConv(in_ch=16 * 2, out_ch=16 * 48)
#         self.adapter_conv7xx = EncoderConv(in_ch=16 * 48 * 2, out_ch=16 * 48)
#
#         self.adapter_match_conv = nn.Conv3d(16 * 2, 16 * 2, kernel_size=5, stride=1, padding=0)
#         self.adapter_match_conv_2 = nn.Conv3d(768 + 32, 768, kernel_size=3, stride=1, padding=1)
#         # ------------------------------Ours
#
#
#         self._deep_supervision = deep_supervision
#         self.do_ds = deep_supervision
#         self.num_classes = num_classes
#         self.conv_op = conv_op
#
#         self.upscale_logits_ops = []
#
#         self.upscale_logits_ops.append(lambda x: x)
#
#         embed_dim = embedding_dim
#         depths = depths
#         num_heads = num_heads
#         patch_size = patch_size
#         window_size = window_size
#         self.model_down = Encoder(pretrain_img_size=crop_size, window_size=window_size, embed_dim=embed_dim,
#                                   patch_size=patch_size, depths=depths, num_heads=num_heads, in_chans=input_channels)
#         self.decoder = Decoder(pretrain_img_size=crop_size, embed_dim=embed_dim, window_size=window_size[::-1][1:],
#                                patch_size=patch_size, num_heads=num_heads[::-1][:-1], depths=depths[::-1][1:])
#
#         self.final = []
#         if self.do_ds:
#
#             for i in range(len(depths) - 1):
#                 self.final.append(final_patch_expanding(embed_dim * 2 ** i, num_classes, patch_size=patch_size))
#
#         else:
#             self.final.append(final_patch_expanding(embed_dim, num_classes, patch_size=patch_size))
#
#         self.final = nn.ModuleList(self.final)
#
#     def forward(self, x):
#
#         seg_outputs = []
#         skips = self.model_down(x)
#         neck = skips[-1]
#
#         # ------------------------Ours
#         x_00_0 = self.adapter_conv00(x)
#         x_0x_0 = self.adapter_conv0x(x)
#         x_0y_0 = self.adapter_conv0y(x)
#         x_0z_0 = self.adapter_conv0z(x)
#         x_0_1 = self.adapter_conv1(torch.cat([x_0x_0, x_0y_0, x_0z_0, x_00_0], dim=1))
#
#         x_2 = self.maxpooling(x_0_1)
#         x_1_1 = self.adapter_conv2xx(x_2)
#
#         x_3 = self.maxpooling(x_1_1)
#         x_2_1 = self.adapter_conv3xx(x_3)
#
#         x_4 = self.maxpooling(x_2_1)
#         x_3_1 = self.adapter_conv4xx(x_4)
#
#         x_5 = self.adapter_match_conv(x_3_1)
#         # x_4_1 = self.adapter_conv5xx(x_5)
#         #
#         # x_6 = self.maxpooling(x_4_1)
#         # x_5_1 = self.adapter_conv6xx(x_6)
#         # #------------------------Ours
#         skips[2] = self.adapter_match_conv_2(torch.cat((x_5,skips[2]), dim=1))
#
#         out = self.decoder(neck, skips)
#
#         if self.do_ds:
#             for i in range(len(out)):
#                 seg_outputs.append(self.final[-(i + 1)](out[i]))
#             # print(seg_outputs[::-1])
#             # print(seg_outputs[2])
#             return seg_outputs[2]
#         else:
#             seg_outputs.append(self.final[0](out[-1]))
#             return seg_outputs[-1]

class nnFormer_new(nn.Module): #--------改R1的版本，其他baseline的结果full trained A类

    def __init__(self, crop_size=[96, 96, 96],
                 embedding_dim=192,
                 input_channels=1,
                 num_classes=3,
                 conv_op=nn.Conv3d,
                 depths=[2, 2, 2, 2],
                 num_heads=[6, 12, 12, 12],
                 patch_size=[4, 4, 4],
                 window_size=[4, 4, 8, 4],
                 deep_supervision=False):

        super(nnFormer_new, self).__init__()

        # ------------------------------Ours
        # self.device = device
        # self.adapter_conv00 = EncoderConv(in_ch=1, out_ch=16)
        # self.adapter_conv0x = DCN_Conv(in_ch=1, out_ch=16, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True,
        #                                device=self.device)
        # self.adapter_conv0y = DCN_Conv(in_ch=1, out_ch=16, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True,
        #                                device=self.device)
        # self.adapter_conv0z = DCN_Conv(in_ch=1, out_ch=16, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True,
        #                                device=self.device)
        # self.adapter_conv1 = EncoderConv(4 * 16, 16)
        #
        # self.adapter_conv = nn.Conv3d(16, 2, 3, padding=1)
        #
        #
        # self.maxpooling = nn.MaxPool3d(2)
        # self.adapter_conv2xx = EncoderConv(in_ch=16, out_ch=16 * 1)
        # self.adapter_conv3xx = EncoderConv(in_ch=16, out_ch=16 * 2)
        # self.adapter_conv4xx = EncoderConv(in_ch=16 * 2, out_ch=16 * 2)
        # self.adapter_conv5xx = EncoderConv(in_ch=16 * 2, out_ch=16 * 2)
        # self.adapter_conv6xx = EncoderConv(in_ch=16 * 2, out_ch=16 * 48)
        # self.adapter_conv7xx = EncoderConv(in_ch=16 * 48 * 2, out_ch=16 * 48)
        #
        # self.adapter_match_conv = nn.Conv3d(16 * 2, 16 * 2, kernel_size=5, stride=1, padding=0)
        # self.adapter_match_conv_2 = nn.Conv3d(768 + 32, 768, kernel_size=3, stride=1, padding=1)
        # ------------------------------Ours


        self._deep_supervision = deep_supervision
        self.do_ds = deep_supervision
        self.num_classes = num_classes
        self.conv_op = conv_op

        self.upscale_logits_ops = []

        self.upscale_logits_ops.append(lambda x: x)

        embed_dim = embedding_dim
        depths = depths
        num_heads = num_heads
        patch_size = patch_size
        window_size = window_size
        self.model_down = Encoder(pretrain_img_size=crop_size, window_size=window_size, embed_dim=embed_dim,
                                  patch_size=patch_size, depths=depths, num_heads=num_heads, in_chans=input_channels)
        self.decoder = Decoder(pretrain_img_size=crop_size, embed_dim=embed_dim, window_size=window_size[::-1][1:],
                               patch_size=patch_size, num_heads=num_heads[::-1][:-1], depths=depths[::-1][1:])

        self.final = []
        if self.do_ds:

            for i in range(len(depths) - 1):
                self.final.append(final_patch_expanding(embed_dim * 2 ** i, num_classes, patch_size=patch_size))

        else:
            self.final.append(final_patch_expanding(embed_dim, num_classes, patch_size=patch_size))

        self.final = nn.ModuleList(self.final)

    def forward(self, x):

        seg_outputs = []
        skips = self.model_down(x)
        neck = skips[-1]

        # ------------------------Ours
        # x_00_0 = self.adapter_conv00(x)
        # x_0x_0 = self.adapter_conv0x(x)
        # x_0y_0 = self.adapter_conv0y(x)
        # x_0z_0 = self.adapter_conv0z(x)
        # x_0_1 = self.adapter_conv1(torch.cat([x_0x_0, x_0y_0, x_0z_0, x_00_0], dim=1))
        #
        # x_2 = self.maxpooling(x_0_1)
        # x_1_1 = self.adapter_conv2xx(x_2)
        #
        # x_3 = self.maxpooling(x_1_1)
        # x_2_1 = self.adapter_conv3xx(x_3)
        #
        # x_4 = self.maxpooling(x_2_1)
        # x_3_1 = self.adapter_conv4xx(x_4)
        #
        # x_5 = self.adapter_match_conv(x_3_1)
        # x_4_1 = self.adapter_conv5xx(x_5)
        #
        # x_6 = self.maxpooling(x_4_1)
        # x_5_1 = self.adapter_conv6xx(x_6)
        # #------------------------Ours
        # skips[2] = self.adapter_match_conv_2(torch.cat((x_5,skips[2]), dim=1))

        out = self.decoder(neck, skips)

        if self.do_ds:
            for i in range(len(out)):
                seg_outputs.append(self.final[-(i + 1)](out[i]))
            # print(seg_outputs[::-1])
            # print(seg_outputs[2])
            return seg_outputs[2]
        else:
            seg_outputs.append(self.final[0](out[-1]))
            return seg_outputs[-1]


# class nnFormer_new(nn.Module): #--------改R1的版本，我们的方法在其他baseline的结果
#
#     def __init__(self, crop_size=[96, 96, 96],
#                  embedding_dim=192,
#                  input_channels=1,
#                  num_classes=2,
#                  conv_op=nn.Conv3d,
#                  depths=[2, 2, 2, 2],
#                  num_heads=[6, 12, 24, 48],
#                  patch_size=[3, 3, 3],
#                  window_size=[4, 4, 8, 4],
#                  deep_supervision=False,
#                  device: str = "cuda:0",):
#
#         super(nnFormer_new, self).__init__()
#
#         # ------------------------------Ours
#         self.device = device
#         self.adapter_conv00 = EncoderConv(in_ch=1, out_ch=16)
#         self.adapter_conv0x = DCN_Conv(in_ch=1, out_ch=16, kernel_size=3, extend_scope=1.0, morph=0, if_offset=True,
#                                        device=self.device)
#         self.adapter_conv0y = DCN_Conv(in_ch=1, out_ch=16, kernel_size=3, extend_scope=1.0, morph=1, if_offset=True,
#                                        device=self.device)
#         self.adapter_conv0z = DCN_Conv(in_ch=1, out_ch=16, kernel_size=3, extend_scope=1.0, morph=2, if_offset=True,
#                                        device=self.device)
#         self.adapter_conv1 = EncoderConv(4 * 16, 16)
#
#         self.adapter_conv = nn.Conv3d(16, 2, 3, padding=1)
#
#
#         self.maxpooling = nn.MaxPool3d(2)
#         self.adapter_conv2xx = EncoderConv(in_ch=16, out_ch=16 * 1)
#         self.adapter_conv3xx = EncoderConv(in_ch=16, out_ch=16 * 2)
#         self.adapter_conv4xx = EncoderConv(in_ch=16 * 2, out_ch=16 * 2)
#         self.adapter_conv5xx = EncoderConv(in_ch=16 * 2, out_ch=16 * 2)
#         self.adapter_conv6xx = EncoderConv(in_ch=16 * 2, out_ch=16 * 48)
#         self.adapter_conv7xx = EncoderConv(in_ch=16 * 48 * 2, out_ch=16 * 48)
#
#         self.adapter_match_conv = nn.Conv3d(16 * 2, 16 * 2, kernel_size=5, stride=1, padding=0)
#         self.adapter_match_conv_2 = nn.Conv3d(768 + 32, 768, kernel_size=3, stride=1, padding=1)
#         # ------------------------------Ours
#
#
#         self._deep_supervision = deep_supervision
#         self.do_ds = deep_supervision
#         self.num_classes = num_classes
#         self.conv_op = conv_op
#
#         self.upscale_logits_ops = []
#
#         self.upscale_logits_ops.append(lambda x: x)
#
#         embed_dim = embedding_dim
#         depths = depths
#         num_heads = num_heads
#         patch_size = patch_size
#         window_size = window_size
#         self.model_down = Encoder(pretrain_img_size=crop_size, window_size=window_size, embed_dim=embed_dim,
#                                   patch_size=patch_size, depths=depths, num_heads=num_heads, in_chans=input_channels)
#         self.decoder = Decoder(pretrain_img_size=crop_size, embed_dim=embed_dim, window_size=window_size[::-1][1:],
#                                patch_size=patch_size, num_heads=num_heads[::-1][:-1], depths=depths[::-1][1:])
#
#         self.final = []
#         if self.do_ds:
#
#             for i in range(len(depths) - 1):
#                 self.final.append(final_patch_expanding(embed_dim * 2 ** i, num_classes, patch_size=patch_size))
#
#         else:
#             self.final.append(final_patch_expanding(embed_dim, num_classes, patch_size=patch_size))
#
#         self.final = nn.ModuleList(self.final)
#
#     def forward(self, x):
#
#         seg_outputs = []
#         skips = self.model_down(x)
#         neck = skips[-1]
#
#         # ------------------------Ours
#         x_00_0 = self.adapter_conv00(x)
#         x_0x_0 = self.adapter_conv0x(x)
#         x_0y_0 = self.adapter_conv0y(x)
#         x_0z_0 = self.adapter_conv0z(x)
#         x_0_1 = self.adapter_conv1(torch.cat([x_0x_0, x_0y_0, x_0z_0, x_00_0], dim=1))
#
#         x_2 = self.maxpooling(x_0_1)
#         x_1_1 = self.adapter_conv2xx(x_2)
#
#         x_3 = self.maxpooling(x_1_1)
#         x_2_1 = self.adapter_conv3xx(x_3)
#
#         x_4 = self.maxpooling(x_2_1)
#         x_3_1 = self.adapter_conv4xx(x_4)
#
#         x_5 = self.adapter_match_conv(x_3_1)
#         # x_4_1 = self.adapter_conv5xx(x_5)
#         #
#         # x_6 = self.maxpooling(x_4_1)
#         # x_5_1 = self.adapter_conv6xx(x_6)
#         # #------------------------Ours
#         skips[2] = self.adapter_match_conv_2(torch.cat((x_5,skips[2]), dim=1))
#
#         out = self.decoder(neck, skips)
#
#         if self.do_ds:
#             for i in range(len(out)):
#                 seg_outputs.append(self.final[-(i + 1)](out[i]))
#             # print(seg_outputs[::-1])
#             # print(seg_outputs[2])
#             return seg_outputs[2]
#         else:
#             seg_outputs.append(self.final[0](out[-1]))
#             return seg_outputs[-1]



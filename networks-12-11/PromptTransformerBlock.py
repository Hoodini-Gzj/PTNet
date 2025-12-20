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


import torch
import torch.nn as nn
from monai.networks.blocks.mlp import MLPBlock
from monai.networks.blocks.selfattention import SABlock
from monai.utils import optional_import
einops, _ = optional_import("einops")

class Adapter1(nn.Module):
    def __init__(self, D_features=768, mlp_ratio=0.25, dropout_rate=0.2, act_layer=nn.GELU, skip_connect=True):
        super().__init__()
        self.skip_connect = skip_connect
        self.D_hidden_features = int(D_features * mlp_ratio)
        self.act = act_layer()
        self.D_features = D_features
        # self.D_fc1 = nn.Linear(self.D_features, self.D_hidden_features)
        # self.D_fc2 = nn.Linear(self.D_hidden_features, self.D_features)
        # #
        # self.D_fc3 = nn.Linear(self.D_features, self.D_hidden_features)
        # self.D_fc4 = nn.Linear(self.D_hidden_features, self.D_features)
        self.qkv = nn.Linear(D_features, D_features, bias=False)
        self.num_heads = 12
        self.head_dim = D_features // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.out_proj = nn.Linear(D_features, D_features)
        self.drop_output = nn.Dropout(dropout_rate)
        self.drop_weights = nn.Dropout(dropout_rate)

    def forward(self, x, size=None, q_frozen=None, v_frozen=None):
        # xs = self.D_fc1(x)
        # xs = self.act(xs)
        # xs = self.D_fc2(xs)
        # if self.skip_connect:
        #     x = x + xs
        # else:
        #     x = xs
        #qkv = 4 12 216 64


        k = einops.rearrange(self.qkv(x), "b h (l d) -> b l h d", l=self.num_heads)
        att_mat = (torch.einsum("blxd,blyd->blxy", q_frozen, k) * self.scale).softmax(dim=-1)
        att_mat = self.drop_weights(att_mat)
        x = torch.einsum("bhxy,bhyd->bhxd", att_mat, v_frozen)
        x = einops.rearrange(x, "b h l d -> b l (h d)")
        x = self.out_proj(x)
        x = self.drop_output(x)


        # xs = self.D_fc1(x)
        # xs = self.act(xs)
        # xs = self.D_fc2(xs)
        # if self.skip_connect:
        #     x = x + xs
        # else:
        #     x = xs


        # xs = self.D_fc3(x)
        # xs = self.act(xs)
        # xs = self.D_fc4(xs)
        # if self.skip_connect:
        #     x = x + xs
        # else:
        #     x = xs


        return x

class Adapter2(nn.Module):
    def __init__(self, D_features=768, mlp_ratio=0.25, act_layer=nn.GELU, skip_connect=True):
        super().__init__()
        self.skip_connect = skip_connect
        self.D_hidden_features = int(D_features * mlp_ratio)
        self.act = act_layer()
        self.D_features = D_features
        self.D_fc1 = nn.Linear(self.D_features, self.D_hidden_features)
        self.D_fc2 = nn.Linear(self.D_hidden_features, self.D_features)

        # self.D_fc3 = nn.Linear(self.D_features, self.D_hidden_features)
        # self.D_fc4 = nn.Linear(self.D_hidden_features, self.D_features)

    def forward(self, x, size=None, q_frozen=None, v_frozen=None):
        xs = self.D_fc1(x)
        xs = self.act(xs)
        xs = self.D_fc2(xs)
        if self.skip_connect:
            x = x + xs
        else:
            x = xs

        # xs = self.D_fc3(x)
        # xs = self.act(xs)
        # xs = self.D_fc4(xs)
        # if self.skip_connect:
        #     x = x + xs
        # else:
        #     x = xs

        return x

class Adapter2_AVIT(nn.Module):
    def __init__(self, D_features=768, mlp_ratio=0.25, act_layer=nn.GELU, skip_connect=True):
        super().__init__()
        self.skip_connect = skip_connect
        self.D_hidden_features = int(D_features * mlp_ratio)
        self.act = act_layer()
        self.D_features = D_features
        self.D_fc1 = nn.Linear(self.D_features, self.D_hidden_features)
        self.D_fc2 = nn.Linear(self.D_hidden_features, self.D_features)

        # self.D_fc3 = nn.Linear(self.D_features, self.D_hidden_features)
        # self.D_fc4 = nn.Linear(self.D_hidden_features, self.D_features)

    def forward(self, x, size=None, q_frozen=None, v_frozen=None):
        xs = self.D_fc1(x)
        xs = self.act(xs)
        xs = self.D_fc2(xs)

        return xs

class TransformerBlock(nn.Module):
    """
    A transformer block, based on: "Dosovitskiy et al.,
    An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale <https://arxiv.org/abs/2010.11929>"
    """

    def __init__(
        self,
        hidden_size: int,
        mlp_dim: int,
        num_heads: int,
        dropout_rate: float = 0.0,
    ) -> None:
        """
        Args:
            hidden_size: dimension of hidden layer.
            mlp_dim: dimension of feedforward layer.
            num_heads: number of attention heads.
            dropout_rate: faction of the input units to drop.

        """

        super().__init__()

        if not (0 <= dropout_rate <= 1):
            raise ValueError("dropout_rate should be between 0 and 1.")


        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size should be divisible by num_heads.")

        self.mlp = MLPBlock(hidden_size, mlp_dim, dropout_rate)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attn = SABlock(hidden_size, num_heads, dropout_rate)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.adapt_method = 'MLP'
        self.adapter1 = Adapter1()
        if self.adapt_method == 'MLP':
            self.adapter1 = nn.ModuleList([Adapter2() for _ in range(1)])
            self.adapter2 = nn.ModuleList([Adapter1() for _ in range(1)])
            # self.adapter_skip_1 = MLPBlock(hidden_size, mlp_dim, dropout_rate)
            # self.adapter_skip_2 = nn.LayerNorm(hidden_size)
            # self.adapter_skip_3 = SABlock(hidden_size, num_heads, dropout_rate)
            # self.adapter_skip_4 = nn.LayerNorm(hidden_size)

    def forward(self, x):
        #####################################################第一个版本_我们的
        # print(x)

        # ada = self.adapter_skip_2(x)
        # ada = self.adapter_skip_1(ada)
        # ada = ada + x
        # ada = self.adapter_skip_3(ada)
        # ada = self.adapter_skip_4(ada)
        #



        # B, N, D = x.shape
        #
        # # if self.adapt_method:
        # #     xs1 = self.adapter1[0](x, D)
        # if self.adapt_method:
        #     xs1_1 = self.adapter1[0](x, D)
        # xs1, q_frozen, v_frozen = self.attn(self.norm1(xs1_1))
        # if self.adapt_method:
        #     xs1_1 = self.adapter2[0](xs1, D, q_frozen, v_frozen)
        # x = x + xs1 + xs1_1
        #
        # # xs2_1 = self.adapter2[0](x, D, q_frozen, v_frozen)
        # xs2 = self.mlp(self.norm2(x))
        # # if self.adapt_method:
        #     # xs2_1 = self.adapter2[0](xs2, D, q_frozen, v_frozen)
        #     # xs2 = self.adapter2[0](xs2, D)
        # x = x + xs2
        #########################################################第二个版本_我们的

        B, N, D = x.shape

        # if self.adapt_method:
        #     xs1 = self.adapter1[0](x, D)
        if self.adapt_method:
            xs1_1 = self.adapter1[0](x, D)
        # xs1 = self.attn(self.norm1(xs1_1))
        # xs1, q_frozen, v_frozen = self.attn(self.norm1(xs1_1)) #monai升级到1.3.2 之前写的没了
        xs1 = self.attn(self.norm1(xs1_1))  # monai升级到1.3.2 之前写的没了
        # if self.adapt_method:
        #     xs1_1 = self.adapter2[0](xs1, D, q_frozen, v_frozen)
        x = x + xs1 #+ xs1_1

        # xs2_1 = self.adapter2[0](x, D, q_frozen, v_frozen)
        xs2 = self.mlp(self.norm2(x))
        # if self.adapt_method:
        # xs2_1 = self.adapter2[0](xs2, D, q_frozen, v_frozen)
        # xs2 = self.adapter2[0](xs2, D)
        x = x + xs2

        return x


class TransformerBlock_AVIT(nn.Module):
    """
    A transformer block, based on: "Dosovitskiy et al.,
    An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale <https://arxiv.org/abs/2010.11929>"
    """

    def __init__(
            self,
            hidden_size: int,
            mlp_dim: int,
            num_heads: int,
            dropout_rate: float = 0.0,
    ) -> None:
        """
        Args:
            hidden_size: dimension of hidden layer.
            mlp_dim: dimension of feedforward layer.
            num_heads: number of attention heads.
            dropout_rate: faction of the input units to drop.

        """

        super().__init__()

        if not (0 <= dropout_rate <= 1):
            raise ValueError("dropout_rate should be between 0 and 1.")

        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size should be divisible by num_heads.")

        self.mlp = MLPBlock(hidden_size, mlp_dim, dropout_rate)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attn = SABlock(hidden_size, num_heads, dropout_rate)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.adapt_method = 'MLP'
        self.adapter1 = Adapter1()
        if self.adapt_method == 'MLP':
            self.adapter1 = nn.ModuleList([Adapter2_AVIT() for _ in range(1)])
            self.adapter2 = nn.ModuleList([Adapter2_AVIT() for _ in range(1)])
            # self.adapter_skip_1 = MLPBlock(hidden_size, mlp_dim, dropout_rate)
            # self.adapter_skip_2 = nn.LayerNorm(hidden_size)
            # self.adapter_skip_3 = SABlock(hidden_size, num_heads, dropout_rate)
            # self.adapter_skip_4 = nn.LayerNorm(hidden_size)

    def forward(self, x):



        B, N, D = x.shape
        temp, _, _ = self.attn(self.norm1(x))
        temp = self.adapter1[0](temp, D)
        x = x + temp

        temp = self.mlp(self.norm2(x))
        temp = self.adapter2[0](temp, D)
        x = x + temp
        return x

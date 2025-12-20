import torch
import torch.nn as nn

class Conv3DSelfAttention(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(Conv3DSelfAttention, self).__init__()

        # 3D卷积层用于计算 query、key 和 value
        self.conv_query = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.conv_key = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.conv_value = nn.Conv3d(in_channels, out_channels, kernel_size)

        # 注意力缩放系数
        self.scale = 1.0 / (out_channels ** 0.5)

    def forward(self, x):
        # 计算 query、key 和 value
        query = self.conv_query(x)
        key = self.conv_key(x)
        value = self.conv_value(x)

        # 计算注意力分数
        attention_scores = torch.matmul(query.view(query.size(0), -1, query.size(-3), query.size(-2), query.size(-1)),
                                       key.view(key.size(0), -1, key.size(-3), key.size(-2), key.size(-1)).permute(0, 1, 4, 3, 2))
        attention_scores = attention_scores * self.scale

        # 执行 softmax 操作获得注意力权重
        attention_weights = nn.functional.softmax(attention_scores, dim=-1)

        # 使用注意力权重加权 value
        attended_value = torch.matmul(attention_weights, value.view(value.size(0), -1, value.size(-3), value.size(-2), value.size(-1)))

        return attended_value

# 示例用法
input_channels = 48
output_channels = 48
kernel_size = 3

# 创建 Conv3DSelfAttention 模块
conv_3d_self_attention = Conv3DSelfAttention(input_channels, output_channels, kernel_size)

# 随机输入
x = torch.randn(4, input_channels, 96, 96, 96)

# 前向传播
output = conv_3d_self_attention(x)
print("Input shape:", x.shape)
print("Output shape after Conv3DSelfAttention:", output.shape)

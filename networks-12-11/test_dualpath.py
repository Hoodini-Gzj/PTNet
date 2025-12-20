# import torch
# import torch.nn.functional as F
#
# class CrossAttentionLayer(torch.nn.Module):
#     def __init__(self, input_size1, input_size2):
#         super(CrossAttentionLayer, self).__init__()
#
#         # Assuming the last dimension is the feature dimension
#         self.input_size1 = input_size1
#         self.input_size2 = input_size2
#
#         # Linear transformation for Q, K, and V for both inputs
#         self.W_q1 = torch.nn.Linear(input_size1[-1], input_size1[-1])
#         self.W_k1 = torch.nn.Linear(input_size1[-1], input_size1[-1])
#         self.W_v1 = torch.nn.Linear(input_size1[-1], input_size1[-1])
#
#         self.W_q2 = torch.nn.Linear(input_size2[-1], input_size2[-1])
#         self.W_k2 = torch.nn.Linear(input_size2[-1], input_size2[-1])
#         self.W_v2 = torch.nn.Linear(input_size2[-1], input_size2[-1])
#
#     def scaled_dot_product_attention(self, Q, K, V):
#         d_k = Q.size(-1)
#         scores = torch.matmul(Q, K.transpose(-2, -1)) / torch.sqrt(torch.tensor(d_k).float())  # Convert d_k to float tensor
#         attention_weights = F.softmax(scores, dim=-1)
#         output = torch.matmul(attention_weights, V)
#         return output, attention_weights
#
#     def forward(self, x1, x2):
#         Q1 = self.W_q1(x1)
#         K1 = self.W_k1(x1)
#         V1 = self.W_v1(x1)
#
#         Q2 = self.W_q2(x2)
#         K2 = self.W_k2(x2)
#         V2 = self.W_v2(x2)
#
#         # Attention from tensor 1 to tensor 2
#         output1, attention_weights1_2 = self.scaled_dot_product_attention(Q1, K2, V2)
#
#         # Attention from tensor 2 to tensor 1
#         output2, attention_weights2_1 = self.scaled_dot_product_attention(Q2, K1, V1)
#
#         return output1, attention_weights1_2, output2, attention_weights2_1
#
# # Example usage
# input_size1 = (1, 1728, 1032)
# input_size2 = (1, 576, 1032)
#
# tensor1 = torch.randn(input_size1)
# tensor2 = torch.randn(input_size2)
#
# cross_attention_layer = CrossAttentionLayer(input_size1, input_size2)
# output1, attention_weights1_2, output2, attention_weights2_1 = cross_attention_layer(tensor1, tensor2)
#
# print('1')
import tkinter as tk
from tkinterdnd2 import TkinterDnD, DND_FILES
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

def process_and_visualize_image(image_path):
    # 加载和处理图像
    processed_image = load_and_preprocess_image(image_path)

    # 可视化处理后的图像
    plt.imshow(processed_image, cmap='gray', vmin=-1, vmax=1)
    plt.title('Processed Image')
    plt.colorbar()
    plt.show()

def load_and_preprocess_image(image_path):
    # 读入图像
    image = Image.open(image_path)

    # 转为灰度图
    gray_image = image.convert('L')

    # 将图像转为NumPy数组
    image_array = np.array(gray_image)

    # 将像素值缩放到-1到1之间
    scaled_image = (image_array / 127.5) - 1.0

    return scaled_image

def on_drop(event):
    file_path = event.data
    if file_path:
        process_and_visualize_image(file_path)

# 创建主窗口
root = TkinterDnD.Tk()
root.title("Image Processor")

# 设置窗口支持拖放
root.drop_target_register(DND_FILES)
root.dnd_bind('<<Drop>>', on_drop)

# 添加标签说明拖放操作
label = tk.Label(root, text="拖动图片到这里执行操作", pady=20)
label.pack()

# 运行主循环
root.mainloop()

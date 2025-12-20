import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os

class ProjectExciteLayer(nn.Module):
    """
    Redesign the spatial information integration method for
    feature recalibration, based on the original
    Project & Excite Module
    """

    def __init__(self, num_channels, D, H, W, reduction_ratio=2):
        """
        :param num_channels: No of input channels
        :param D, H, W: Spatial dimension of the input feature cube
        :param reduction_ratio: By how much should the num_channels should be reduced
        """
        super(ProjectExciteLayer, self).__init__()
        num_channels_reduced = num_channels // reduction_ratio
        self.reduction_ratio = reduction_ratio
        self.convModule = nn.Sequential(
            nn.Conv3d(in_channels=num_channels, out_channels=num_channels_reduced, kernel_size=1, stride=1),\
            nn.ReLU(inplace=True),\
            nn.Conv3d(in_channels=num_channels_reduced, out_channels=num_channels, kernel_size=1, stride=1),\
            nn.Sigmoid())
        self.spatialdim = [D, H, W]
        self.D_squeeze = nn.Conv3d(in_channels=D, out_channels=1, kernel_size=1, stride=1)
        self.H_squeeze = nn.Conv3d(in_channels=H, out_channels=1, kernel_size=1, stride=1)
        self.W_squeeze = nn.Conv3d(in_channels=W, out_channels=1, kernel_size=1, stride=1)

    def forward(self, input_tensor):
        """
        :param input_tensor: X, shape = (batch_size, num_channels, D, H, W)
        :return: output tensor, mapping
        """
        squared_tensor = torch.pow(input_tensor, exponent=2)

        # Project:
        # Weight along channels and different axes
        D, H, W = self.spatialdim[0], self.spatialdim[1], self.spatialdim[2]
        D_channel = input_tensor.permute(0, 2, 1, 3, 4)  # B, D, C, H, W
        H_channel = input_tensor.permute(0, 3, 2, 1, 4)  # B, H, D, C, W

        squeeze_tensor_1D = self.D_squeeze(D_channel)  # B, 1, C, H, W

        squeeze_tensor_W = squeeze_tensor_1D.permute(0, 3, 1, 2, 4)  # B, H, 1, C, W
        squeeze_tensor_W = self.H_squeeze(squeeze_tensor_W).permute(0, 3, 2, 1, 4)  # B, C, 1, 1, W

        squeeze_tensor_H = squeeze_tensor_1D.permute(0, 4, 1, 3, 2)  # B, W, 1, H, C
        squeeze_tensor_H = self.W_squeeze(squeeze_tensor_H).permute(0, 4, 2, 3, 1)  # B, C, 1, H, 1

        squeeze_tensor_D = self.H_squeeze(H_channel).permute(0, 4, 2, 1, 3)  # B, W, D, 1, C
        squeeze_tensor_D = self.W_squeeze(squeeze_tensor_D).permute(0, 4, 2, 3, 1)  # B, C, D, 1, 1

        final_squeeze_tensor = squeeze_tensor_W + squeeze_tensor_H + squeeze_tensor_D
        # Excitation:
        final_squeeze_tensor = self.convModule(final_squeeze_tensor)

        output_tensor = torch.mul(input_tensor, final_squeeze_tensor)

        feature_mapping = torch.sum(squared_tensor, dim=1, keepdim=True)

        return output_tensor, feature_mapping
class UNet3D(nn.Module):
    """
    Baseline model for pulmonary airway segmentation
    """

    def __init__(self, in_channels=1, out_channels=1, coord=False, Dmax=96, Hmax=96, Wmax=96):
        """
        :param in_channels: input channel numbers
        :param out_channels: output channel numbers
        :param coord: boolean, True=Use coordinates as position information, False=not
        """
        super(UNet3D, self).__init__()
        self.pe1 = ProjectExciteLayer(16, Dmax, Hmax, Wmax)
        self.pe2 = ProjectExciteLayer(32, Dmax // 2, Hmax // 2, Wmax // 2)
        self.pe3 = ProjectExciteLayer(64, Dmax // 4, Hmax // 4, Wmax // 4)
        self.pe4 = ProjectExciteLayer(128, Dmax // 8, Hmax // 8, Wmax // 8)
        self.pe5 = ProjectExciteLayer(256, Dmax // 16, Hmax // 16, Wmax // 16)
        self.pe6 = ProjectExciteLayer(128, Dmax // 8, Hmax // 8, Wmax // 8)
        self.pe7 = ProjectExciteLayer(64, Dmax // 4, Hmax // 4, Wmax // 4)
        self.pe8 = ProjectExciteLayer(32, Dmax // 2, Hmax // 2, Wmax // 2)
        self.pe9 = ProjectExciteLayer(16, Dmax, Hmax, Wmax)
        self._in_channels = in_channels
        self._out_channels = out_channels
        self._coord = coord
        self.pooling = nn.MaxPool3d(kernel_size=(2, 2, 2))
        self.upsampling = nn.Upsample(scale_factor=2)
        self.conv1 = nn.Sequential(
            nn.Conv3d(in_channels=self._in_channels, out_channels=8, kernel_size=3, stride=1, padding=1),
            nn.InstanceNorm3d(8),
            nn.ReLU(inplace=True),
            nn.Conv3d(8, 16, 3, 1, 1),
            nn.InstanceNorm3d(16),
            nn.ReLU(inplace=True))

        self.conv2 = nn.Sequential(
            nn.Conv3d(16, 16, kernel_size=3, stride=1, padding=1),
            nn.InstanceNorm3d(16),
            nn.ReLU(inplace=True),
            nn.Conv3d(16, 32, 3, 1, 1),
            nn.InstanceNorm3d(32),
            nn.ReLU(inplace=True))

        self.conv3 = nn.Sequential(
            nn.Conv3d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.InstanceNorm3d(32),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 64, 3, 1, 1),
            nn.InstanceNorm3d(64),
            nn.ReLU(inplace=True))

        self.conv4 = nn.Sequential(
            nn.Conv3d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.InstanceNorm3d(64),
            nn.ReLU(inplace=True),
            nn.Conv3d(64, 128, 3, 1, 1),
            nn.InstanceNorm3d(128),
            nn.ReLU(inplace=True))

        self.conv5 = nn.Sequential(
            nn.Conv3d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.InstanceNorm3d(128),
            nn.ReLU(inplace=True),
            nn.Conv3d(128, 256, 3, 1, 1),
            nn.InstanceNorm3d(256),
            nn.ReLU(inplace=True))

        self.conv6 = nn.Sequential(
            nn.Conv3d(256 + 128, 128, kernel_size=3, stride=1, padding=1),
            nn.InstanceNorm3d(128),
            nn.ReLU(inplace=True),
            nn.Conv3d(128, 128, 3, 1, 1),
            nn.InstanceNorm3d(128),
            nn.ReLU(inplace=True))

        self.conv7 = nn.Sequential(
            nn.Conv3d(128 + 64, 64, 3, 1, 1),
            nn.InstanceNorm3d(64),
            nn.ReLU(inplace=True),
            nn.Conv3d(64, 64, 3, 1, 1),
            nn.InstanceNorm3d(64),
            nn.ReLU(inplace=True))

        self.conv8 = nn.Sequential(
            nn.Conv3d(64 + 32, 32, 3, 1, 1),
            nn.InstanceNorm3d(32),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 32, 3, 1, 1),
            nn.InstanceNorm3d(32),
            nn.ReLU(inplace=True))

        if self._coord:
            num_channel_coord = 3
        else:
            num_channel_coord = 0
        self.conv9 = nn.Sequential(
            nn.Conv3d(32 + 16 + num_channel_coord, 16, 3, 1, 1),
            nn.InstanceNorm3d(16),
            nn.ReLU(inplace=True),
            nn.Conv3d(16, 16, 3, 1, 1),
            nn.InstanceNorm3d(16),
            nn.ReLU(inplace=True))

        self.sigmoid = nn.Sigmoid()
        self.conv10 = nn.Conv3d(16, self._out_channels, 1, 1, 0)

    def forward(self, input, coordmap=None):
        """
        :param input: shape = (batch_size, num_channels, D, H, W) \
        :param coordmap: shape = (batch_size, 3, D, H, W)
        :return: output segmentation tensor, attention mapping
        """
        conv1 = self.conv1(input)
        x = self.pooling(conv1)

        conv2 = self.conv2(x)
        x = self.pooling(conv2)

        conv3 = self.conv3(x)
        x = self.pooling(conv3)

        conv4 = self.conv4(x)
        x = self.pooling(conv4)

        conv5 = self.conv5(x)

        x = self.upsampling(conv5)
        x = torch.cat([x, conv4], dim=1)
        conv6 = self.conv6(x)

        x = self.upsampling(conv6)
        x = torch.cat([x, conv3], dim=1)
        conv7 = self.conv7(x)

        x = self.upsampling(conv7)
        x = torch.cat([x, conv2], dim=1)
        conv8 = self.conv8(x)

        x = self.upsampling(conv8)

        if self._coord and (coordmap is not None):
            x = torch.cat([x, conv1, coordmap], dim=1)
        else:
            x = torch.cat([x, conv1], dim=1)

        conv9 = self.conv9(x)

        x = self.conv10(conv9)

        x = self.sigmoid(x)

        mapping3 = torch.sum(torch.pow(conv3, exponent=2), dim=1, keepdim=True)
        mapping4 = torch.sum(torch.pow(conv4, exponent=2), dim=1, keepdim=True)
        mapping5 = torch.sum(torch.pow(conv5, exponent=2), dim=1, keepdim=True)
        mapping6 = torch.sum(torch.pow(conv6, exponent=2), dim=1, keepdim=True)
        mapping7 = torch.sum(torch.pow(conv7, exponent=2), dim=1, keepdim=True)
        mapping8 = torch.sum(torch.pow(conv8, exponent=2), dim=1, keepdim=True)
        mapping9 = torch.sum(torch.pow(conv9, exponent=2), dim=1, keepdim=True)

        return x, [mapping3, mapping4, mapping5, mapping6, mapping7, mapping8, mapping9]


if __name__ == '__main__':
    net = UNet3D(in_channels=1, out_channels=2)
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    net = net.cuda()
    x = torch.rand(1, 1, 96, 96, 96)
    x = x.cuda()
    y = net(x)
    # print(net)
    print('Number of network parameters:', sum(param.numel() for param in net.parameters()))
# Number of network parameters: 4118849 Baseline


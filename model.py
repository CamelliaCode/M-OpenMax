import sys

from torch.nn import Linear

sys.path.append("../..")
import torch
import torch.nn as nn
import torch.nn.functional as F
from complexcnn import *

class ConvNet(nn.Module):
    def __init__(self, num_classes=20, feature_dim=128):
        super(ConvNet, self).__init__()
        self.layer1 = nn.Sequential(
            ComplexConv(1, 64, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.MaxPool1d(kernel_size=2))
        self.layer2 = nn.Sequential(
            ComplexConv(64, 64, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.MaxPool1d(kernel_size=2))
        self.layer3 = nn.Sequential(
            ComplexConv(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.MaxPool1d(kernel_size=2))
        self.layer4 = nn.Sequential(
            ComplexConv(64, 64, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.MaxPool1d(kernel_size=2))
        self.layer5 = nn.Sequential(
            ComplexConv(64, 64, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.MaxPool1d(kernel_size=2))
        self.layer6 = nn.Sequential(
            ComplexConv(64, 64, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.MaxPool1d(kernel_size=2))
        self.layer7 = nn.Sequential(
            ComplexConv(64, 64, kernel_size=3, stride=1, padding=0),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.MaxPool1d(kernel_size=2))
        # self.layer8 = nn.Sequential(
        #     ComplexConv(64, 64, kernel_size=3, stride=1, padding=0),
        #     nn.ReLU(),
        #     nn.BatchNorm1d(128),
        #     nn.MaxPool1d(kernel_size=2))
        # self.layer9 = nn.Sequential(
        #     ComplexConv(64, 64, kernel_size=3, stride=1, padding=0),
        #     nn.ReLU(),
        #     nn.BatchNorm1d(128),
        #     nn.MaxPool1d(kernel_size=2))
        self.flatten = nn.Flatten()
        self.linear1 = Linear(768, feature_dim)
        self.linear2 = Linear(128, num_classes)

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.layer6(x)
        x = self.layer7(x)
        # x = self.layer8(x)
        # x = self.layer9(x)
        # x = x.reshape(x.size(0), -1)
        x = self.flatten(x)
        feature = self.linear1(x)
        logits = self.linear2(feature)
        return feature, logits




if __name__ == "__main__":
    x = torch.rand([10,2,1024])
    net = ConvNet(20, 128)
    print(net)
    feature, logits = net(x)
    print(feature.shape)
    print(logits.shape)


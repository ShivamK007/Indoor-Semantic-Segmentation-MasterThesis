import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------
# CBAM Block
# ---------------------------
class CBAM(nn.Module):
    def __init__(self, channels, reduction=16, kernel_size=7, enabled=True):
        super().__init__()
        self.enabled = enabled

        # Channel attention
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.shared_mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
        )
        self.sigmoid_c = nn.Sigmoid()

        # Spatial attention
        self.spatial = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        if not self.enabled:
            return x

        # channel att
        avg_out = self.shared_mlp(self.avg_pool(x))
        max_out = self.shared_mlp(self.max_pool(x))
        x = x * self.sigmoid_c(avg_out + max_out)

        # spatial att
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        max_pool, _ = torch.max(x, dim=1, keepdim=True)
        x = x * self.spatial(torch.cat([avg_pool, max_pool], dim=1))

        return x


# ---------------------------
# SE Block
# ---------------------------
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16, enabled=True):
        super().__init__()
        self.enabled = enabled

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        if not self.enabled:
            return x

        b, c, _, _ = x.size()
        y = self.pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


# ---------------------------
# Lightweight HarDNet-inspired Encoder + UNet decoder
# ---------------------------
class HardNetUNet_CBAM_SE(nn.Module):
    def __init__(self, num_classes=12, use_cbam=True, use_se=True):
        super().__init__()

        # ---- Encoder ----
        self.enc1 = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            SEBlock(64, enabled=use_se)   # SE in shallow block
        )

        self.enc2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            CBAM(128, enabled=use_cbam)  # CBAM in deeper encoder
        )

        # ---- Decoder ----
        self.dec = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, num_classes, 1)
        )

    def forward(self, x):
        size = x.shape[2:]

        x = self.enc1(x)
        x = self.enc2(x)
        x = self.dec(x)

        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)

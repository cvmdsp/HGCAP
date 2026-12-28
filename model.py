
import torch
import torch.nn as nn
import torch.nn.functional as F
import geoopt


left_hemisphere_indices = [0, 1, 3, 5, 6, 7, 8, 9, 14, 15, 16, 17, 18, 23, 24, 25, 26, 27, 32, 33, 34, 35, 36, 41, 42,
                           43, 44, 45, 50, 51, 52, 53, 57, 58, 59]
right_hemisphere_indices = [1, 2, 4, 9, 10, 11, 12, 13, 18, 19, 20, 21, 22, 27, 28, 29, 30, 31, 36, 37, 38, 39, 40, 45,
                            46, 47, 48, 49, 53, 54, 55, 56, 59, 60, 61]



class CCE(nn.Module):


    def __init__(self, dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = dim // num_heads
        assert self.head_dim * num_heads == dim, "dim must be divisible by num_heads"


        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)


        self.out_proj = nn.Linear(dim, dim)


        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)


        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout)
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x_query, x_key_value):

        B, N_q, D = x_query.shape
        _, N_kv, _ = x_key_value.shape


        residual = x_query


        x_query = self.norm1(x_query)
        x_key_value = self.norm1(x_key_value)


        Q = self.q_proj(x_query).reshape(B, N_q, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(x_key_value).reshape(B, N_kv, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(x_key_value).reshape(B, N_kv, self.num_heads, self.head_dim).transpose(1, 2)

        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        attn_output = torch.matmul(attn_weights, V)
        attn_output = attn_output.transpose(1, 2).reshape(B, N_q, D)

        output = self.out_proj(attn_output)
        output = self.dropout(output)

        output = residual + output


        residual = output
        output = self.norm2(output)
        output = residual + self.ffn(output)

        return output


class ISE(nn.Module):


    def __init__(self, dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = dim // num_heads

        self.qkv_proj = nn.Linear(dim, dim * 3)
        self.out_proj = nn.Linear(dim, dim)

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout)
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        B, N, D = x.shape
        residual = x

        x = self.norm1(x)


        qkv = self.qkv_proj(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        Q, K, V = qkv[0], qkv[1], qkv[2]


        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        attn_output = torch.matmul(attn_weights, V)
        attn_output = attn_output.transpose(1, 2).reshape(B, N, D)

        output = self.out_proj(attn_output)
        output = self.dropout(output)
        output = residual + output


        residual = output
        output = self.norm2(output)
        output = residual + self.ffn(output)

        return output



class HCAF(nn.Module):


    def __init__(self, dim, num_heads=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.num_layers = num_layers


        self.left_self_attn = nn.ModuleList([
            ISE(dim, num_heads, dropout)
            for _ in range(num_layers)
        ])
        self.left_cross_attn = nn.ModuleList([
            CCE(dim, num_heads, dropout)
            for _ in range(num_layers)
        ])


        self.right_self_attn = nn.ModuleList([
            ISE(dim, num_heads, dropout)
            for _ in range(num_layers)
        ])
        self.right_cross_attn = nn.ModuleList([
            CCE(dim, num_heads, dropout)
            for _ in range(num_layers)
        ])


        self.fusion_gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, 1),
            nn.Sigmoid()
        )


        self.fusion_proj = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

    def forward(self, left_feat, right_feat):


        for i in range(self.num_layers):

            left_self = self.left_self_attn[i](left_feat)
            right_self = self.right_self_attn[i](right_feat)


            left_cross = self.left_cross_attn[i](left_self, right_self)
            right_cross = self.right_cross_attn[i](right_self, left_self)


            left_feat = left_feat + left_cross
            right_feat = right_feat + right_cross

        return left_feat, right_feat


# ================= DynamicConv2d =================
class DynamicConv2d(nn.Module):
    """动态卷积核 (IDConv)"""

    def __init__(self, dim, kernel_size=3, reduction_ratio=4, num_groups=2, bias=True):
        super().__init__()
        self.num_groups = num_groups
        self.K = kernel_size
        self.weight = nn.Parameter(torch.empty(num_groups, dim, kernel_size, 1))
        self.pool = nn.AdaptiveAvgPool2d(output_size=(kernel_size, 1))
        self.proj = nn.Sequential(
            nn.Conv2d(dim, max(1, dim // reduction_ratio), kernel_size=1),
            nn.GELU(),
            nn.Conv2d(max(1, dim // reduction_ratio), dim * num_groups, kernel_size=1)
        )
        if bias:
            self.bias = nn.Parameter(torch.empty(num_groups, dim))
        else:
            self.bias = None
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.trunc_normal_(self.weight, std=0.02)
        if self.bias is not None:
            nn.init.trunc_normal_(self.bias, std=0.02)

    def forward(self, x):
        B, C, H, W = x.shape
        assert W == 1, "DynamicConv2d expects W == 1"

        scale = self.proj(self.pool(x)).reshape(B, self.num_groups, C, self.K, 1)
        scale = torch.softmax(scale, dim=1)
        weight = scale * self.weight.unsqueeze(0)
        weight = torch.sum(weight, dim=1)
        weight = weight.reshape(-1, 1, self.K, 1)

        if self.bias is not None:
            scale_b = self.proj(torch.mean(x, dim=[-2, -1], keepdim=True))
            scale_b = torch.softmax(scale_b.reshape(B, self.num_groups, C), dim=1)
            bias = scale_b * self.bias.unsqueeze(0)
            bias = torch.sum(bias, dim=1).flatten(0)
        else:
            bias = None

        x_ = x.reshape(1, -1, H, W)
        out = F.conv2d(x_, weight=weight, padding=(self.K // 2, 0), groups=B * C, bias=bias)
        out = out.reshape(B, C, H, W)
        return out


# ================= SeparableConvEncoder =================
class SeparableConvEncoder(nn.Module):
    def __init__(self, in_channels=1, hidden_dim=64):
        super().__init__()
        self.depthwise = nn.Conv1d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels)
        self.pointwise = nn.Conv1d(in_channels, hidden_dim, kernel_size=1)
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.act = nn.ReLU()

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.act(x)


# ================= Hyperbolic GCN Layer =================
class HyperbolicGCNLayer(nn.Module):


    def __init__(self, in_dim, hidden_dim, out_dim=None, c=0.6, use_rbf=True, bias=True):
        super().__init__()
        self.c = c
        self.manifold = geoopt.PoincareBall(c=c)

        self.linear_in = nn.Linear(in_dim, hidden_dim, bias=bias)
        if out_dim is None:
            out_dim = hidden_dim
        self.out_proj = nn.Linear(hidden_dim, out_dim, bias=bias)

        self.sigma_param = nn.Parameter(torch.tensor(1.0))
        self.use_rbf = use_rbf
        self.act = nn.ReLU()
        self.norm = nn.LayerNorm(out_dim)

    def pairwise_hyperbolic_distance(self, x_h):
        B, N, D = x_h.shape
        x1 = x_h.unsqueeze(2)
        x2 = x_h.unsqueeze(1)
        dist = self.manifold.dist(x1, x2)
        return dist

    def distance_to_adj(self, dist):
        sigma = F.softplus(self.sigma_param) + 1e-6
        if self.use_rbf:
            A = torch.exp(- (dist ** 2) / (2.0 * (sigma ** 2)))
        else:
            A = torch.softmax(-dist, dim=-1)

        B, N, _ = A.shape
        eye = torch.eye(N, device=A.device).unsqueeze(0)
        A = A * (1.0 - eye)

        row_sum = A.sum(dim=-1, keepdim=True)
        A = A / (row_sum + 1e-9)
        return A

    def forward(self, x):
        B, N, in_dim = x.shape
        x_lin = self.linear_in(x)
        x_h = self.manifold.expmap0(x_lin)
        x_h = self.manifold.projx(x_h)

        dist = self.pairwise_hyperbolic_distance(x_h)
        A = self.distance_to_adj(dist)

        x_t = self.manifold.logmap0(x_h)
        x_agg = torch.matmul(A, x_t)

        x_out = self.out_proj(x_agg)
        x_out = self.act(x_out)
        x_out = self.norm(x_out)

        return x_out


# ================= Hemisphere Processor (改进版) =================
class HemisphereProcessorWithHTFM(nn.Module):


    def __init__(self, seq_len=62, in_dim=64, hidden_dim=64, num_layers=2, c=0.6,
                 left_indices=None, right_indices=None, use_htfm=True, num_heads=4):
        super().__init__()
        self.seq_len = seq_len
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.c = c
        self.use_htfm = use_htfm

        self.left_idx = left_indices if left_indices is not None else left_hemisphere_indices
        self.right_idx = right_indices if right_indices is not None else right_hemisphere_indices


        self.left_layers = nn.ModuleList([
            HyperbolicGCNLayer(in_dim if i == 0 else hidden_dim, hidden_dim, out_dim=hidden_dim, c=c)
            for i in range(num_layers)
        ])
        self.right_layers = nn.ModuleList([
            HyperbolicGCNLayer(in_dim if i == 0 else hidden_dim, hidden_dim, out_dim=hidden_dim, c=c)
            for i in range(num_layers)
        ])


        if self.use_htfm:
            self.htfm = HCAF(
                dim=hidden_dim,
                num_heads=num_heads,
                num_layers=2
            )

        self.left_out_proj = nn.Linear(hidden_dim, in_dim)
        self.right_out_proj = nn.Linear(hidden_dim, in_dim)

    def forward(self, band_feats):

        device = band_feats[0].device

        left_pooled = []
        right_pooled = []

        for x in band_feats:
            B, Seq, D = x.shape
            left_feats = x[:, self.left_idx, :].to(device)
            right_feats = x[:, self.right_idx, :].to(device)


            hl = left_feats
            for layer in self.left_layers:
                hl = layer(hl)

            hr = right_feats
            for layer in self.right_layers:
                hr = layer(hr)


            if self.use_htfm:
                hl, hr = self.htfm(hl, hr)


            hl_proj = self.left_out_proj(hl)
            hr_proj = self.right_out_proj(hr)


            hl_pool = hl_proj.mean(dim=1)
            hr_pool = hr_proj.mean(dim=1)

            left_pooled.append(hl_pool)
            right_pooled.append(hr_pool)

        return left_pooled, right_pooled


# ================= Multi-Scale Pooling =================
class MultiScalePoolingPostDynamic(nn.Module):


    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.conv3 = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.conv5 = nn.Conv1d(dim, dim, kernel_size=5, padding=2, groups=dim)
        self.project = nn.Conv1d(dim * 4, dim, kernel_size=1)

    def forward(self, x):

        b1 = self.conv3(x)
        b2 = self.conv5(x)
        b3 = x.mean(dim=2, keepdim=True).repeat(1, 1, x.size(2))
        strip = x.mean(dim=1, keepdim=True)
        b4 = strip.expand(-1, x.size(1), -1)
        concat = torch.cat([b1, b2, b3, b4], dim=1)
        out = self.project(concat)
        return out


class BandWiseHyperbolicSingleBranch(nn.Module):
    def __init__(self, input_dim=1, embed_dim=64, seq_len=62, num_classes=4,
                 dropout=0.3, num_bands=5, in_channels=62, hyp_gcn_layers=2,
                 use_htfm=True, num_heads=4):
        super().__init__()
        self.num_bands = num_bands
        self.seq_len = seq_len
        self.in_channels = in_channels
        self.embed_dim = embed_dim


        self.input_bn = nn.BatchNorm2d(1)


        self.encoder = SeparableConvEncoder(in_channels=1, hidden_dim=embed_dim)


        self.band_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )


        self.position = nn.Parameter(torch.randn(1, seq_len, embed_dim))


        self.hem_proc = HemisphereProcessorWithHTFM(
            seq_len=seq_len,
            in_dim=embed_dim,
            hidden_dim=embed_dim,
            num_layers=hyp_gcn_layers,
            c=0.6,
            left_indices=left_hemisphere_indices,
            right_indices=right_hemisphere_indices,
            use_htfm=use_htfm,
            num_heads=num_heads
        )


        self.dynamic_conv = DynamicConv2d(dim=embed_dim, kernel_size=3, num_groups=2)


        self.post_msp = MultiScalePoolingPostDynamic(embed_dim)


        self.weight_gen = nn.Sequential(
            nn.Conv1d(in_channels=2, out_channels=16, kernel_size=1),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Conv1d(in_channels=16, out_channels=1, kernel_size=1),
            nn.Sigmoid()
        )


        self.pool = nn.AdaptiveAvgPool1d(1)
        self.flatten = nn.Flatten()
        self.feature_proj = nn.Sequential(
            nn.Linear(in_channels * num_bands, 200),
            nn.BatchNorm1d(200),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.feature_proj_embed = nn.Sequential(
            nn.Linear(embed_dim, 200),
            nn.BatchNorm1d(200),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.fusion = nn.Sequential(
            nn.Linear(200 * 2, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 200),
            nn.BatchNorm1d(200),
            nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.Linear(200, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):

        B, C, M = x.shape
        assert M == self.num_bands, f"Expected num_bands={self.num_bands}, got {M}"

        x_in = x.unsqueeze(1)
        x_bn = self.input_bn(x_in).squeeze(1)


        band_features = []
        for b in range(M):
            band_slice = x_bn[:, :, b].unsqueeze(1)
            enc = self.encoder(band_slice)
            enc_t = enc.transpose(1, 2)
            pos = self.position[:, :enc_t.size(1), :].to(enc_t.device)
            enc_t = enc_t + pos
            proj = self.band_proj(enc_t)
            band_features.append(proj)


        left_pooled_list, right_pooled_list = self.hem_proc(band_features)

        left_tensor = torch.stack(left_pooled_list, dim=-1)
        right_tensor = torch.stack(right_pooled_list, dim=-1)


        left_in = left_tensor.unsqueeze(-1)
        right_in = right_tensor.unsqueeze(-1)

        left_dyn = self.dynamic_conv(left_in).squeeze(-1)
        right_dyn = self.dynamic_conv(right_in).squeeze(-1)


        left_dyn = self.post_msp(left_dyn)
        right_dyn = self.post_msp(right_dyn)


        left_band_pool = left_dyn.mean(dim=1)
        right_band_pool = right_dyn.mean(dim=1)
        merge = torch.stack([left_band_pool, right_band_pool], dim=1)
        w = self.weight_gen(merge)
        fused_tensor = w * left_dyn + (1.0 - w) * right_dyn


        x1_feature = self.feature_proj(self.flatten(x_bn))
        x2_pool = fused_tensor.mean(dim=-1)
        x2_feature = self.feature_proj_embed(x2_pool)

        fused = self.fusion(torch.cat([x1_feature, x2_feature], dim=1))
        out = self.classifier(fused)

        return out, fused, left_dyn, right_dyn

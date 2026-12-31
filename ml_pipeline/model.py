import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim), nn.BatchNorm1d(dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(dim, dim), nn.BatchNorm1d(dim),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))

class CropResNetDNN(nn.Module):
    def __init__(self, num_features: int, cat_cardinalities: list[int], num_classes: int, hidden_dim: int = 192, num_blocks: int = 2):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(c, min(16, max(4, (c + 1) // 2))) for c in cat_cardinalities])
        in_dim = num_features + sum(e.embedding_dim for e in self.embeddings)
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.SiLU())
        self.blocks = nn.Sequential(*[ResidualBlock(hidden_dim) for _ in range(num_blocks)])
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x = torch.cat([x_num] + embs, dim=1) if embs else x_num
        return self.head(self.blocks(self.in_proj(x)))

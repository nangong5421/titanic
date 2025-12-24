import torch
import torch.nn as nn

class TitanicMLP(nn.Module):
    def __init__(self, numeric_dim, cat_vocab_sizes, emb_dim=16, hidden_dims=[128, 64], dropout=0.2):
        super(TitanicMLP, self).__init__()
        
        self.embeddings = nn.ModuleList([
            nn.Embedding(vocab_size + 1, emb_dim)
            for vocab_size in cat_vocab_sizes
        ])
        
        total_emb_dim = len(cat_vocab_sizes) * emb_dim
        input_dim = total_emb_dim + numeric_dim
        
        layers = []
        curr_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(curr_dim, h_dim))
            layers.append(nn.BatchNorm1d(h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            curr_dim = h_dim
        
        layers.append(nn.Linear(curr_dim, 1))
        
        self.mlp = nn.Sequential(*layers)
        
    def forward(self, x_num, x_cat):
        embeddings = []
        for i, emb_layer in enumerate(self.embeddings):
            cat_idx = x_cat[:, i].long() + 1
            embeddings.append(emb_layer(cat_idx))
            
        x_emb = torch.cat(embeddings, dim=1)
        x = torch.cat([x_emb, x_num], dim=1)
        
        return self.mlp(x)

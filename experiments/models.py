"""Full-data baseline models and the exact normalized LightGCN operator."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Popularity:
    def __init__(self, order, counts):
        self.order = np.asarray(order, dtype=np.int64)
        self.counts = np.asarray(counts, dtype=np.int64)
        self.rank = np.empty(len(order), dtype=np.int32)
        self.rank[self.order] = np.arange(1, len(order)+1)

    def target_rank(self, targets):
        targets = np.asarray(targets, dtype=np.int64)
        valid = (targets >= 0) & (targets < len(self.rank))
        result = np.full(len(targets), len(self.rank)+1, dtype=np.int64)
        result[valid] = self.rank[targets[valid]]
        return result


class BPRMF(nn.Module):
    def __init__(self, n_users, n_items, dim=16):
        super().__init__()
        self.n_users = int(n_users); self.n_items = int(n_items); self.dim = int(dim)
        self.user = nn.Embedding(n_users, dim, sparse=True)
        self.item = nn.Embedding(n_items, dim, sparse=True)
        nn.init.normal_(self.user.weight, std=0.05)
        nn.init.normal_(self.item.weight, std=0.05)

    def loss(self, users, positive, negative, regularization=1e-4):
        u = self.user(users); p = self.item(positive); n = self.item(negative)
        ranking = F.softplus(-((u*p).sum(-1) - (u*n).sum(-1))).mean()
        penalty = (u.square().sum()+p.square().sum()+n.square().sum())/(2*len(users))
        return ranking + regularization*penalty


class BipartiteOperator:
    def __init__(self, ptr, items, normalized_values, n_users, n_items, device):
        # Both CSR index arrays must have the SAME dtype. Mixed dtypes can fail in cuSPARSE.
        if int(ptr[-1]) >= np.iinfo(np.int32).max:
            raise ValueError("This implementation needs <2^31 Train unique pairs")
        crow = torch.from_numpy(np.array(ptr, dtype=np.int32, copy=True)).to(device)
        col = torch.from_numpy(np.array(items, dtype=np.int32, copy=True)).to(device)
        values = torch.from_numpy(np.array(normalized_values, dtype=np.float32, copy=True)).to(device)
        self.forward = torch.sparse_csr_tensor(crow, col, values, size=(n_users,n_items), device=device, check_invariants=True)
        self.reverse = self.forward.transpose(0,1).to_sparse_csr()
        self.nu = int(n_users)

    def __call__(self, embedding):
        users = torch.sparse.mm(self.forward, embedding[self.nu:])
        items = torch.sparse.mm(self.reverse, embedding[:self.nu])
        return torch.cat([users, items])


class LightGCN(nn.Module):
    def __init__(self, n_users, n_items, dim=16, layers=1):
        super().__init__()
        self.n_users=int(n_users); self.n_items=int(n_items); self.dim=int(dim); self.layers=int(layers)
        self.embedding=nn.Parameter(torch.empty(n_users+n_items,dim))
        nn.init.normal_(self.embedding,std=0.05)

    def propagate(self, operator):
        x=self.embedding; total=x
        for _ in range(self.layers):
            x=operator(x); total=total+x
        return total/(self.layers+1)


def bpr_proxy_loss(proxy, users, positive, negative, total_examples):
    """Exact contribution to the epoch's full-batch mean, with sparse proxy gradients."""
    u=proxy(users);p=proxy(positive);n=proxy(negative)
    return F.softplus(-((u*p).sum(-1)-(u*n).sum(-1))).sum()/total_examples

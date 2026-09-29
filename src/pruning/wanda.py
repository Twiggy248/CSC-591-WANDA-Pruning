# The wanda pruning algorithm (see prune_wanda.py in Wanda repo)

def compute_wanda_scores(weight, activation_norm):
    # Sij = |Wij| \dot ||Xj||_2
    pass


def create_wanda_mask(weight, activation_norm, sparsity):
    pass


def apply_mask(weight, mask):
    pass


# W: Weight Matrix (C_out, C_in)
# X: Input Matrix (N * L, C_in)
# s: desired sparsity (0 < s > 1)
# def prune(W, X, s):
#     metric = W.abs() * X.norm(p=2, dim=0)

#     _, sorted_idx = torch.sort(metric, dim=1)
#     pruned_idx = sorted_idx[:,:int(C_in * s)]
#     W.scatter_(dim=1, index=pruned_idx, src=0)

#     return W
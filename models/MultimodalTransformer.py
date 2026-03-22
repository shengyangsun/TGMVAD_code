import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as torch_init
from models.Transformer import *
import copy


def normalize(*xs):
    return [None if x is None else F.normalize(x, dim=-1) for x in xs]


def infoNCE(f_a, f_b, temperature=0.5):
    b, t, d = f_a.size()
    exp_mat_all = torch.exp(torch.matmul(f_a, f_b.transpose(1, 2)) / temperature)

    total_loss = .0
    for i in range(b):
        exp_mat = exp_mat_all[i]
        positive_mat = torch.diag(exp_mat)
        exp_mat_transpose = exp_mat.t()
        loss_i = torch.mean(-torch.log(positive_mat / torch.sum(exp_mat, dim=-1)))
        loss_i += torch.mean(-torch.log(positive_mat / torch.sum(exp_mat_transpose, dim=-1)))
        total_loss += loss_i
    return total_loss / b


class MultimodalTransformer(nn.Module):
    def __init__(self, args):
        super(MultimodalTransformer, self).__init__()
        dropout = args.dropout
        nhead = args.nhead
        hid_dim = args.hid_dim
        ffn_dim = args.ffn_dim
        n_transformer_layer = args.n_transformer_layer
        n_bottleneck = args.n_bottleneck
        self.topk_bags = args.topk_bags

        if args.dataset_name == "XD":
            self.audio_modal = True
            self.fc_a = nn.Linear(args.a_feature_size, hid_dim)
        else:
            self.audio_modal = False
        self.fc_v = nn.Linear(args.v_feature_size, hid_dim)
        self.fc_f = nn.Linear(args.f_feature_size, hid_dim)
        self.fc_t = nn.Linear(args.t_feature_size, hid_dim)
        self.msa = SelfAttentionBlock(TransformerLayer(hid_dim, MultiHeadAttention(nhead, hid_dim), PositionwiseFeedForward(hid_dim, ffn_dim), dropout))
        self.bottle_msa = SelfAttentionBlock(TransformerLayer(hid_dim, MultiHeadAttention(nhead, hid_dim), PositionwiseFeedForward(hid_dim, ffn_dim), dropout))

        self.MST = MultiScale_Transformer(hid_dim, n_head=nhead, dropout=dropout, n_bottleneck=n_bottleneck, bottleneck_std=args.bottleneck_std,
                                          fixed_number_of_bottlenecks=args.fixed_number_of_bottlenecks)
        self.add = args.add
        if args.add == True:
            d_mmt, h_mmt = hid_dim, 4
        else:
            if self.audio_modal == True:
                d_mmt, h_mmt = hid_dim * 12, 12
            else:
                d_mmt, h_mmt = hid_dim * 6, 6

        self.mm_transformer = MultilayerTransformer(
            TransformerLayer(d_mmt, MultiHeadAttention(h=h_mmt, d_model=d_mmt),
                             PositionwiseFeedForward(d_mmt, d_mmt), dropout), n_transformer_layer)
        self.MIL = MIL(d_mmt, topk_bags=args.topk_bags, topk_clips=args.topk_clips)
        self.regressor = nn.Sequential(nn.Linear(hid_dim, 64), nn.ReLU(), nn.Dropout(0.3),
                                       nn.Linear(64, 32), nn.Dropout(0.3),
                                       nn.Linear(32, 1), nn.Sigmoid())
        
        self.text_regressor = nn.Sequential(nn.Linear(hid_dim, 64), nn.ReLU(), nn.Dropout(0.3),nn.Linear(64, 32), nn.Dropout(0.3), nn.Linear(32, 1), nn.Sigmoid())


    def forward(self, f_a, f_v, f_f, f_t, f_t_sum_logits, train_mode, return_feat=False, return_bottleweight=False):  # audio, RGB, flow

        f_v, f_f, f_t = self.fc_v(f_v), self.fc_f(f_f), self.fc_t(f_t)

        if train_mode:
            b, num_seg, num_clips_per_seg, d = f_v.size()
        else:
            num_clips_per_seg, d = f_v.size()
            b, num_seg = 1, 1

        f_v, f_f, f_t = f_v.view(b*num_seg, num_clips_per_seg, d), f_f.view(b*num_seg, num_clips_per_seg, d), f_t.view(b*num_seg, num_clips_per_seg, d)
        f_v, f_f, f_t = self.msa(f_v), self.msa(f_f), self.msa(f_t)

        if self.audio_modal:
            f_a = self.fc_a(f_a)
            f_a = f_a.view(b*num_seg, num_clips_per_seg, d)
            f_a = self.msa(f_a)
        
        if f_t_sum_logits != None:
            if train_mode == True:
                f_t_sum_logits = f_t_sum_logits.view(b, num_seg)

        if self.audio_modal:
            f_av, b_av = self.MST(f_a, f_v)
            f_va, b_va = self.MST(f_v, f_a)
            f_af, b_af = self.MST(f_a, f_f)
            f_fa, b_fa = self.MST(f_f, f_a)
            f_at, b_at = self.MST(f_a, f_t)
            f_ta, b_ta = self.MST(f_t, f_a)

        f_vf, b_vf = self.MST(f_v, f_f)
        f_fv, b_fv = self.MST(f_f, f_v)

        f_vt, b_vt = self.MST(f_v, f_t)
        f_tv, b_tv = self.MST(f_t, f_v)
        f_ft, b_ft = self.MST(f_f, f_t)
        f_tf, b_tf = self.MST(f_t, f_f)

        if self.audio_modal:
            bottle_cat = torch.cat([b_av, b_va, b_af, b_fa, b_at, b_ta, b_vf, b_fv, b_vt, b_tv, b_ft, b_tf], dim=1)
        else:
            bottle_cat = torch.cat([b_vf, b_fv, b_vt, b_tv, b_ft, b_tf], dim=1)

        bottle_cat = self.bottle_msa(bottle_cat)

        bottle_weight = self.regressor(bottle_cat)
        loss_infoNCE = .0 

        if self.audio_modal:
            f_av, f_va, f_af, f_fa, f_at, f_ta, f_vf, f_fv, f_vt, f_tv, f_ft, f_tf = [bottle_weight[:, i, :].view([-1, 1, 1]) * f
                                                  for i, f in enumerate([f_av, f_va, f_af, f_fa, f_at, f_ta, f_vf, f_fv, f_vt, f_tv, f_ft, f_tf])]
        else:
            f_vf, f_fv, f_vt, f_tv, f_ft, f_tf = [bottle_weight[:, i, :].view([-1, 1, 1]) * f for i, f in enumerate([f_vf, f_fv, f_vt, f_tv, f_ft, f_tf])] 

        if self.add:
            if self.audio_modal:
                f_comb = torch.sum([f_av, f_va, f_af, f_fa, f_at, f_ta, f_vf, f_fv, f_vt, f_tv, f_ft, f_tf], dim=-1)
            else:
                f_comb = torch.sum([f_vf, f_fv, f_vt, f_tv, f_ft, f_tf], dim=-1) 
        else:
            if self.audio_modal:
                f_comb = torch.cat([f_av, f_va, f_af, f_fa, f_at, f_ta, f_vf, f_fv, f_vt, f_tv, f_ft, f_tf], dim=-1)
            else:
                f_comb = torch.cat([f_vf, f_fv, f_vt, f_tv, f_ft, f_tf], dim=-1)
        f_comb = self.mm_transformer(f_comb)
        f_comb = f_comb.view(b, num_seg, num_clips_per_seg, -1)
        MIL_logits = self.MIL(f_comb, f_t_sum_logits, train_mode)

        if return_bottleweight:
            return MIL_logits, bottle_weight
        if return_feat:
            return MIL_logits, f_comb
        return MIL_logits, loss_infoNCE


class MIL(nn.Module):
    def __init__(self, input_dim, topk_bags, topk_clips, dropout_rate=0.6):
        super(MIL, self).__init__()
        self.regressor = nn.Sequential(nn.Linear(input_dim, 512), nn.ReLU(), nn.Dropout(dropout_rate),
                                       nn.Linear(512, 32), nn.Dropout(dropout_rate),
                                       nn.Linear(32, 1), nn.Sigmoid())
        self.topk_bags = topk_bags
        self.topk_clips = topk_clips

    def forward(self, f_comb, f_t_sum_logits, train_mode):
        comb_out = self.regressor(f_comb)
        comb_out = comb_out.squeeze(-1)
        if train_mode:
            score_topk, _ = torch.topk(comb_out, k=int(comb_out.shape[-1] // self.topk_clips + 1), dim=-1, largest=True)
            score_topk = torch.mean(score_topk, dim=-1) #[b, num_seg]
            if f_t_sum_logits != None:
                score_topk = score_topk * f_t_sum_logits
            score_topk, _ = torch.topk(score_topk, k=int(score_topk.shape[-1] // self.topk_bags + 1), dim=-1, largest=True)
            score_topk = torch.mean(score_topk, dim=-1)

            return score_topk
        else:
            return comb_out

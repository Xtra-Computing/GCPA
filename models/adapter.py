from torch import nn
import torch
import torch.nn.functional as F
from torch.nn import BatchNorm2d, LayerNorm as LayerNorm2d


class MyLinear(nn.Linear):
    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)


class MyPReLU(nn.Module):
    def __init__(self):
        super(MyPReLU, self).__init__()
        self.prelu = nn.PReLU()

    def forward(self, x):
        return self.prelu(x)


def get_activation(activation):
    if activation == "prelu":
        return MyPReLU()
    elif activation == "relu":
        return nn.ReLU()
    elif activation == "leaky_relu":
        return nn.LeakyReLU()
    elif activation == "gelu":
        return nn.GELU()
    elif activation is None:
        return torch.nn.Identity()
    else:
        raise NotImplementedError(f"Activation {activation} not implemented")


class MyMLP(nn.Module):
    def __init__(
        self,
        in_channels,
        units_list,
        activation,
        drop_rate,
        bn,
        output_activation,
        output_drop_rate,
        output_bn,
        output_bias=True,
        ln=False,
        output_ln=False,
        bn_2d=False,
        output_ln_2d=False,
    ):
        super().__init__()
        layers = []
        units_list = [in_channels] + units_list  

        for i in range(len(units_list) - 1):
            if i < len(units_list) - 2:
                layers.append(MyLinear(units_list[i], units_list[i + 1]))
                if bn:
                    layers.append(nn.BatchNorm1d(units_list[i + 1]))  
                if ln:
                    layers.append(nn.LayerNorm(units_list[i + 1]))
                if bn_2d:
                    layers.append(BatchNorm2d(units_list[i + 1]))
                layers.append(get_activation(activation))  
                layers.append(nn.Dropout(drop_rate))
            else:
                layers.append(MyLinear(units_list[i], units_list[i + 1], bias=output_bias))
                if output_bn:
                    layers.append(nn.BatchNorm1d(units_list[i + 1]))
                if output_ln:
                    layers.append(nn.LayerNorm(units_list[i + 1]))
                if output_ln_2d:
                    layers.append(LayerNorm2d(units_list[i + 1]))
                layers.append(get_activation(output_activation))  
                layers.append(nn.Dropout(output_drop_rate))

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class Transformer(nn.Module):
    def __init__(
        self,
        in_units,
        att_units,
        out_units,
        ff_units_list,
        v_in_units=None,
        num_heads=1,
        drop_rate=0.0,
        att_drop_rate=0.0,
        att_ln=True,
        att_activation=None,
        use_self_output=False,
        ff_drop_rate=0.0,
        ff_activation="gelu",
        ff_output_activation=None,
        ff_output_drop_rate=0.0,
        ff_output_ln=False,
        att_residual=True,
        ff_residual=True,
        use_v=True,
    ) -> None:
        super().__init__()
        self.q_linear = MyLinear(in_units, att_units)
        self.k_linear = MyLinear(in_units, att_units)
        self.use_v = use_v

        if v_in_units is None:
            v_in_units = in_units
        if self.use_v:
            self.v_linear = MyLinear(v_in_units, out_units)

        self.use_self_output = use_self_output
        if use_self_output:
            self.self_output_linear = MyLinear(in_units, in_units)

        self.ff_units_list = ff_units_list
        self.att_dropout = nn.Dropout(att_drop_rate)

        if att_ln:
            self.ln = nn.LayerNorm(out_units)
        else:
            self.ln = None

        self.att_activation = get_activation(att_activation)
        self.dropout = nn.Dropout(drop_rate)

        if len(ff_units_list) == 0:
            self.ff = None
        else:
            self.ff = MyMLP(
                out_units,
                ff_units_list,
                activation=ff_activation,
                drop_rate=ff_drop_rate,
                bn=False,
                output_activation=None,
                output_drop_rate=0.0,
                output_bn=False,
                ln=False,
                output_ln=False,
            )

        self.ff_output_activation = get_activation(ff_output_activation)
        self.ff_output_dropout = nn.Dropout(ff_output_drop_rate)

        if len(ff_units_list) > 0:
            self.ff_output_ln = nn.LayerNorm(ff_units_list[-1]) if ff_output_ln else None

        self.att_residual = att_residual
        self.ff_residual = ff_residual
        self.num_heads = num_heads

    def forward(
        self,
        q,
        k=None,
        v=None,
        bias=None,
        q_pe=None,
        k_pe=None,
        use_causal_mask=False,
        use_reversed_mask=False,
        att_mask=None,
        return_all=False,
    ):
        if k is None:
            k = q
        if v is None:
            v = k

        if q_pe is not None:
            Q = self.q_linear(q + q_pe)
        else:
            Q = self.q_linear(q)

        if k_pe is not None:
            K = self.k_linear(k + k_pe)
        else:
            K = self.k_linear(k)

        if self.use_v:
            V = self.v_linear(v)
        else:
            V = v

        Q_ = Q.view(Q.size(0), Q.size(1), self.num_heads, -1).permute(0, 2, 1, 3)
        K_ = K.view(K.size(0), K.size(1), self.num_heads, -1).permute(0, 2, 1, 3)
        V_ = V.view(V.size(0), V.size(1), self.num_heads, -1).permute(0, 2, 1, 3)

        sim_logits = Q_ @ K_.transpose(-2, -1)
        sim_logits = sim_logits / (Q_.size(-1) ** 0.5)

        if bias is not None:
            sim_logits = sim_logits + bias.unsqueeze(1)

        if use_reversed_mask:
            pass

        if use_causal_mask:
            mask = (
                torch.tril(torch.ones(sim_logits.size(-2), sim_logits.size(-1)), diagonal=0)
                .to(sim_logits.device)
                .bool()
            )
            mask = mask.unsqueeze(0).unsqueeze(0).repeat(sim_logits.size(0), self.num_heads, 1, 1)
            sim_logits = torch.where(mask, sim_logits, -1e9)

        if att_mask is not None:
            sim_logits = torch.where(att_mask, sim_logits, -1e9)

        sim = F.softmax(sim_logits, dim=-1)
        dropped_sim = self.att_dropout(sim)
        att_h = dropped_sim @ V_
        att_h = att_h.permute(0, 2, 1, 3).contiguous().view(q.size(0), q.size(1), -1)

        if self.use_self_output:
            att_h = self.self_output_linear(att_h)

        att_h = self.dropout(att_h)

        if self.att_residual:
            att_h = att_h + q

        if self.ln is not None:
            att_h = self.ln(att_h)

        att_h = self.att_activation(att_h)

        if self.ff is None:
            ff_h = att_h
        else:
            ff_h = self.ff(att_h)
            ff_h = self.ff_output_dropout(ff_h)

            if self.ff_residual:
                ff_h = ff_h + att_h

            if self.ff_output_ln is not None:
                ff_h = self.ff_output_ln(ff_h)

            ff_h = self.ff_output_activation(ff_h)

        if return_all:
            sim_logits_list = [sim_logits[:, i].squeeze(1) for i in range(sim_logits.size(1))]
            return ff_h, sim_logits_list

        return ff_h


class TransformerAdapter(nn.Module):
    def __init__(self, n_feat, n_cls, graph, args, n_hid=128, n_head=2) -> None:
        super().__init__()
        hid = n_hid
        self.args = args
        self.n_cls = n_cls
        self.graph = graph

        self.transformer1 = Transformer(
            in_units=hid,
            att_units=hid,
            out_units=hid,
            ff_units_list=[hid, hid],
            ff_drop_rate=0.1,
            ff_activation="prelu",
            ff_output_activation=None,
            num_heads=n_head,
            att_drop_rate=0.1,
            drop_rate=0.1,
            use_self_output=True,
        )

        self.transformer2 = Transformer(
            in_units=hid,
            att_units=hid,
            out_units=hid,
            ff_units_list=[],
            num_heads=n_head,
            att_drop_rate=0.1,
            drop_rate=0.1,
            use_self_output=True,
        )

        self.input_mlp = MyMLP(
            n_feat,
            [hid],
            activation="prelu",
            drop_rate=0.5,
            bn=False,
            output_activation=None,
            output_drop_rate=0.0,
            output_bn=False,
            ln=False,
            output_ln=True,
        )

        self.cls_pe = nn.Parameter(torch.zeros(n_cls, hid))

        self.output_mlp = MyMLP(
            hid,
            [n_feat * 4, n_feat],
            activation="prelu",
            drop_rate=0.5,
            bn=True,
            output_activation=None,
            output_drop_rate=0.0,
            output_bn=False,
            ln=False,
            output_ln=False,
        )

        self.transformer_input_dropout = nn.Dropout(0.1)
        self.transformer_output_dropout = nn.Dropout(0.1)

    def forward(self, d):
        args = self.args
        orig_x = d["orig_prop_feat"]
        sampling_matrix = d["sampling_matrix"]
        x = sampling_matrix @ orig_x
        y = d["label"]

        h = x
        h = self.input_mlp(h)
        pe = self.cls_pe[y]
        h = h + pe
        h = h.unsqueeze(0)
        h = self.transformer_input_dropout(h)
        h = self.transformer2(h)
        h = h.squeeze(0)
        h = self.output_mlp(h)

        return h


class MLPAdapter(nn.Module):
    def __init__(
        self,
        in_dim,
        out_dim,
        hidden=256,
        nlayers=2,
        dropout=0.5,
        dropout_input=0,
        with_bn=0,
        residual_ratio=0,
        with_inout_ln=0,
        args=None,
    ):
        super().__init__()
        self.args = args
        self.residual_ratio = residual_ratio
        self.dropout = nn.Dropout(dropout)
        self.dropout_input = nn.Dropout(dropout_input)
        self.dropout_output = nn.Dropout(0.1)
        self.with_bn = with_bn
        self.with_inout_ln = with_inout_ln

        self.layers = nn.ModuleList([])
        if nlayers == 1:
            self.layers.append(MyLinear(in_dim, out_dim))
        else:
            self.layers.append(MyLinear(in_dim, hidden))
            for i in range(nlayers - 2):
                self.layers.append(MyLinear(hidden, hidden))
            self.layers.append(MyLinear(hidden, out_dim))

        if with_bn:
            self.bns = torch.nn.ModuleList()
            for _ in range(nlayers - 1):
                self.bns.append(nn.BatchNorm1d(hidden))

        if with_inout_ln:
            self.ln_in = nn.LayerNorm(in_dim)
            self.ln_out = nn.LayerNorm(out_dim)

        self.scaler = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, d):
        args = self.args
        inp = d[f"prop_feat_{args.nlayers_prop}"]
        y = d["label"]

        if self.with_inout_ln:
            inp = self.ln_in(inp)

        x = self.dropout_input(inp)

        for ix, layer in enumerate(self.layers):
            emb = x
            x = layer(x)
            if ix != len(self.layers) - 1:
                x = self.bns[ix](x) if self.with_bn else x
                x = F.relu(x)
                x = self.dropout(x)

        if self.residual_ratio > 0:
            x = x * (1 - self.residual_ratio) + inp * self.residual_ratio
            if self.with_inout_ln:
                x = self.ln_out(x)

        return x


class MyLoss(nn.Module):
    def __init__(self, alpha=1.0):
        super().__init__()
        self.alpha = alpha

    def forward(self, logits, labels):
        standard_bce_loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        decay_factors = 0.5 + F.sigmoid(-self.alpha * standard_bce_loss)
        scaled_loss = standard_bce_loss * decay_factors
        return scaled_loss


if __name__ == "__main__":
    model = Transformer(
        in_units=128,
        att_units=512,
        out_units=128,
        ff_units_list=[512, 128],
        num_heads=8,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    k = 20
    batch_size, seq_length, feature_size = 10, k + 1, 128
    q = torch.randn(batch_size, k, feature_size).to(device)  
    output = model(q)
    print("Output shape:", output.shape)

import torch
from einops import rearrange, einsum
from cs336_basics.config import TrainConfig


class Linear(torch.nn.Module):
    def __init__(self, in_features:int, out_features:int, weights=None, device=None, dtype=None):
        self.in_features = in_features
        self.out_features = out_features
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__()

        # no bias for now

        if weights is not None:
            self.weights = torch.nn.Parameter(weights.detach().clone().to(**factory_kwargs))
        else:
            self.weights = torch.nn.Parameter(torch.empty((out_features, in_features), **factory_kwargs))

            # see notes for why the Xavier variance is needed here
            std = (2 / (in_features + out_features)) ** 0.5
            torch.nn.init.trunc_normal_(self.weights, mean=0, std=std,a=-3 * std, b=3 * std)


    def forward(self, input: torch.Tensor) -> torch.Tensor:

        # return einsum(input, self.weights, "batch seq in_features, out_features in_features -> batch seq out_features") 
        return einsum(input, self.weights,"... in_features, out_features in_features -> ... out_features")


class Embedding(torch.nn.Module):
    def __init__(self, num_embeddings, embedding_dim, weights=None, device=None, dtype=None):
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

        if weights is not None:
            self.embedding_matrix = torch.nn.Parameter(weights.detach().clone().to(**factory_kwargs))
        else:
            self.embedding_matrix = torch.nn.Parameter(torch.empty((num_embeddings, embedding_dim), **factory_kwargs))
            torch.nn.init.trunc_normal_(self.embedding_matrix, mean=0, std=1, a=-3, b=3)
        

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:

        # The forward method should select the embedding 
        # vector for each token ID by indexing into an embedding matrix of shape (vocab_size, d_model) using a 
        # torch.LongTensor of token IDs with shape (batch_size, sequence_length)
        
        return self.embedding_matrix[token_ids]

class RMSNorm(torch.nn.Module):
    def __init__(self, d_model : int, eps: float, weights=None, device=None, dtype=None):
        factory_kwargs = {'device': device, 'dtype': dtype}

        super().__init__()
        self.d_model = d_model
        self.eps = eps
        
        if weights is not None:
            self.learned_para = torch.nn.Parameter(weights.detach().clone().to(**factory_kwargs))
        else:
            self.learned_para = torch.nn.Parameter(torch.ones(d_model, **factory_kwargs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, seq_len, d_model)
        in_dtype = x.dtype
        x = x.to(torch.float32)
        ssq = einsum(x**2, "... D  -> ...").unsqueeze(-1)
        result = x * self.learned_para / torch.sqrt(ssq/self.d_model + self.eps)
        return result.to(in_dtype)


def SiLU(x):
    return x * x.sigmoid()


class SwiGLU(torch.nn.Module):
    def __init__(self, d_model, d_ff, w1_weight=None, w2_weight=None, w3_weight=None, device=None, dtype=None):
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__()
        self.d_model = d_model
        self.d_ff = d_ff
        self.w1 = Linear(self.d_model, self.d_ff, w1_weight, **factory_kwargs)
        self.w2 = Linear(self.d_ff, self.d_model, w2_weight, **factory_kwargs) # pay attention to the dimensions here 
        self.w3 = Linear(self.d_model, self.d_ff, w3_weight, **factory_kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        return self.w2(SiLU(self.w1(x)) * self.w3(x))

class RotaryEmbedding(torch.nn.Module):
    def __init__(self, theta:float, d_k :int, max_seq_len:int, device=None, dtype=None):
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__()
        self.theta = theta
        self.d_k = d_k
        self.max_seq_len = max_seq_len
        self.device = device
        # theta_i,k = i / theta^(2k/d_k) for k = 0, 1, ..., d_k/2 - 1
        # Compute the frequencies for each dimension        

        # (d_k/2, 1)
        self.freqs = self.theta ** (torch.arange(0, self.d_k, 2, device=device) / self.d_k)

        # (seq_len, 1)
        position_ids = torch.arange(max_seq_len, device=self.device).unsqueeze(0)

        # (seq_len, d_k/2)
        angles = position_ids.unsqueeze(-1) / self.freqs.unsqueeze(0)

        # make cos, sin registered buffers for the forward pass
        self.register_buffer("cos", torch.cos(angles), persistent=False)
        self.register_buffer("sin", torch.sin(angles), persistent=False)
       
        
    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, seq_len, d_k)
        # token_positions shape: (batch_size, seq_len)
        # Compute the rotary embeddings for the given token positions
        # Apply rotary embeddings        
        x_rotated = torch.zeros_like(x)
        x_rotated[..., 0::2] = x[..., 0::2] * self.cos[0, token_positions, :] - x[..., 1::2] * self.sin[0, token_positions, :]
        x_rotated[..., 1::2] = x[..., 0::2] * self.sin[0, token_positions, :] + x[..., 1::2] * self.cos[0, token_positions, :]

        return x_rotated

def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    # Subtract the max for numerical stability
    # softmax(v)_i = exp(v_i) / sum_j exp(v_j
    x_max = x.max(dim=dim, keepdim=True).values
    x_exp = torch.exp(x - x_max)
    return x_exp / x_exp.sum(dim=dim, keepdim=True)

def scaled_dot_product_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    d_k = Q.size(-1)
    #scores = torch.matmul(Q, K.transpose(-2, -1)) / torch.sqrt(torch.tensor(d_k, dtype=torch.float32))
    # Q: (batch x) n x d_k, K: (bacth x) m x d_k, V: (batch x) m x d_v
    scores = einsum(Q, K, "... seq_n d_k, ... seq_m d_k -> ... seq_n seq_m") / torch.sqrt(torch.tensor(d_k, dtype=torch.float32))
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    
    attention_weights = softmax(scores, dim=-1)
    attention = einsum(attention_weights, V, "... seq_n seq_m, ... seq_m d_v -> ... seq_n d_v")

    return attention

class MultiheadSelfAttention(torch.nn.Module):
    def __init__(self, d_model: int, num_heads: int, q_proj_weight=None, k_proj_weight=None, v_proj_weight=None, o_proj_weight=None, theta=None, max_seq_len=None, device=None, dtype=None):
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = self.d_v = d_model // num_heads

        self.q_proj = Linear(self.d_model, self.num_heads * self.d_k, q_proj_weight, **factory_kwargs)
        self.k_proj = Linear(self.d_model, self.num_heads * self.d_k, k_proj_weight, **factory_kwargs)
        self.v_proj = Linear(self.d_model, self.num_heads * self.d_k, v_proj_weight, **factory_kwargs)
        self.o_proj = Linear(self.num_heads * self.d_k, self.d_model, o_proj_weight, **factory_kwargs)

        self.theta = theta

        self.max_seq_len = max_seq_len
        if theta is not None and max_seq_len is not None:
            self.rotary_embedding = RotaryEmbedding(theta, self.d_k, max_seq_len, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, token_positions=None) -> torch.Tensor:

        # 1 Project the input into query, key, and value arrays.
        # 2 Reshape each projected array from \((B,T,D)\) to \((B,T,H,d_h)\), then permute to \((B,H,T,d_h)\).
        # 3 Apply scaled dot-product attention within each head, with the required causal mask.
        # 4 Recombine the heads into \((B,T,D)\).
        # 5 Apply the output projection.

        # x shape: (batch_size, seq_len, d_model)
        seq_len = x.size(-2)
        # Project the input to Q, K, V
        # here H d_k = d_model by choice
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)
        
        Q = rearrange(Q,"... seq (head d_k) -> ... head seq d_k", head=self.num_heads)
        K = rearrange(K,"... seq (head d_k) -> ... head seq d_k", head=self.num_heads)
        V = rearrange(V,"... seq (head d_k) -> ... head seq d_k", head=self.num_heads)
      
        # Apply RoPE if theta and max_seq_len are provided
        if self.theta is not None and self.max_seq_len is not None:
            if token_positions is None:
                token_positions = torch.arange(seq_len, device=x.device)
            Q = self.rotary_embedding(Q, token_positions)
            K = self.rotary_embedding(K, token_positions)

                
        causal_mask = torch.tril(torch.ones((seq_len, seq_len), device=x.device)).unsqueeze(0).unsqueeze(0)
        attention_output = scaled_dot_product_attention(Q, K, V, mask=causal_mask)
        # Concatenate heads and project to output
        attention_output_concat = rearrange(attention_output, "... num_heads seq d_v -> ... seq (num_heads d_v)")
        output = self.o_proj(attention_output_concat)

        return output


### 3.5 the full transformer LM
# pre-norm transformer block
class TransformerBlock(torch.nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, weights: dict[str, torch.Tensor] | None=None, theta : float | None=None, max_seq_len: int | None=None, device=None, dtype=None):
    #  torch.Tensor, w1_weight: torch.Tensor, w2_weight: torch.Tensor, w3_weight: torch.Tensor, rmsnorm_weights: torch.Tensor, theta=None, max_seq_len=None, device=None, dtype=None):
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        
        if weights is None:
            weights = {}
        
        self.theta = theta
        self.max_seq_len = max_seq_len

        # Initialize the submodules
        self.attention = MultiheadSelfAttention(d_model, 
                                            num_heads,
                                            weights.get('attn.q_proj.weight'), 
                                            weights.get('attn.k_proj.weight'), 
                                            weights.get('attn.v_proj.weight'), 
                                            weights.get('attn.output_proj.weight'), 
                                            theta=theta, max_seq_len=max_seq_len,
                                            **factory_kwargs,
                                        )
        self.feed_forward = SwiGLU(d_model, d_ff, weights.get('ffn.w1.weight'), weights.get('ffn.w2.weight'), weights.get('ffn.w3.weight'),  **factory_kwargs)
        self.rmsnorm1 = RMSNorm(d_model, eps=1e-5, weights=weights.get('ln1.weight'), **factory_kwargs)
        self.rmsnorm2 = RMSNorm(d_model, eps=1e-5, weights=weights.get('ln2.weight'), **factory_kwargs)

    def forward(self, x: torch.Tensor, token_positions=None) -> torch.Tensor:
        # Pre-norm transformer block
        # 1 Apply RMSNorm to the input.
        # 2 Apply casual multi-head self-attention with RoPE to the normalized input.
        # 3 Add the attention output to the original input (residual connection).
        # 4 Apply RMSNorm to the result of step 3.
        # 5 Apply the feed-forward network to the normalized result from step 4.
        # 6 Add the feed-forward output to the result of step 3 (residual connection).

        x_norm1 = self.rmsnorm1(x)
        attention_output = self.attention(x_norm1, token_positions)
        x_residual1 = x + attention_output

        x_norm2 = self.rmsnorm2(x_residual1)
        feed_forward_output = self.feed_forward(x_norm2)
        x_residual2 = x_residual1 + feed_forward_output

        return x_residual2




'''
def run_transformer_lm(
    vocab_size: int,
    context_length: int,
    d_model: int,
    num_layers: int,
    num_heads: int,
    d_ff: int,
    rope_theta: float,
    weights: dict[str, Tensor],
    in_indices: Int[Tensor, " batch_size sequence_length"],
) -> Float[Tensor, " batch_size sequence_length vocab_size"]:
'''
class TransformerLM(torch.nn.Module):
    def __init__(self, vocab_size: int, context_length: int,  d_model: int, num_layers: int, num_heads: int, d_ff: int, rope_theta: float, weights: dict[str, torch.Tensor] | None=None,  device=None, dtype=None):
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.num_layers = num_layers
       
        if weights is None:
            weights = {}

        self.theta = rope_theta
        self.max_seq_len = context_length

        # Initialize the submodules
        self.embedding = Embedding(vocab_size, d_model, weights.get('token_embeddings.weight'), **factory_kwargs)
        self.transformer_blocks = torch.nn.ModuleList([
            TransformerBlock(
                d_model,
                num_heads, 
                d_ff,
                {
                    key.removeprefix(f"layers.{i}."): value
                    for key, value in weights.items()
                    if key.startswith(f"layers.{i}.")
                },
                theta=rope_theta,
                max_seq_len=context_length,
                **factory_kwargs,
            )
            for i in range(num_layers)
        ])

        self.final_RMSNorm = RMSNorm(d_model, eps=1e-5, weights=weights.get('ln_final.weight'), **factory_kwargs)
        self.final_projection = Linear(d_model, vocab_size, weights.get('lm_head.weight'), **factory_kwargs)


    def forward(self, in_indices: torch.Tensor) -> torch.Tensor:
        # 1 Embed the input token indices.
        # 2 Pass the embeddings through the transformer blocks.
        # 3 Project the final hidden states to the vocabulary size to get logits for each token.

        x = self.embedding(in_indices)

        for block in self.transformer_blocks:
            x = block(x)

        logits = self.final_RMSNorm(x)
        logits = self.final_projection(logits)

        return logits


def build_model(config: TrainConfig) -> TransformerLM:
    model = TransformerLM(
            vocab_size=config.vocab_size,
            context_length=config.context_length,
            d_model=config.d_model,
            num_layers=config.num_layers,
            num_heads=config.num_heads,
            d_ff=config.d_ff,
            rope_theta=config.rope_theta,
            device=config.device, 
        )
    
    return model
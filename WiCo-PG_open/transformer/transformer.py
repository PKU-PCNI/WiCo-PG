"""
https://github.com/dome272/VQGAN-pytorch/blob/main/transformer.py
"""

# Importing Libraries
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformer.mingpt import GPT
import time
import math

class CrossModalGPT(GPT):
    def __init__(self, vocab_size, block_size, n_layer, n_head, n_embd):
        super().__init__(vocab_size, block_size, n_layer, n_head, n_embd)
        self.cross_attn = nn.MultiheadAttention(embed_dim=n_embd, num_heads=n_head)  # 跨模态注意力

    def forward(self, x, context=None):
        x = self.tok_emb(x)  # CIR token embedding
        if context is not None:
            # context = context.long()  # 确保是 LongTensor
            context = self.tok_emb(context)  # RGB token embedding
            x, _ = self.cross_attn(x, context, context)  # CIR 关注 RGB
        return super().forward(x)

class VQGANTransformer(nn.Module):
    def __init__(
        self,
        vqgan: nn.Module, #pl
        vqgan2: nn.Module, # RGB
        device: str = "cuda",
        sos_token: int = 0,
        pkeep: float = 0.5,
        block_size: int = 512,
        n_layer: int = 12,
        n_head: int = 16,
        n_embd: int = 1024,
        freq_input: int = 28,
        n_freq_id: int = 3,           # 新增：频点id种类数
        n_embd_id: int = 32,          # 新增：id embedding维度
        n_embd_phys: int = 32,        # 新增：物理频率编码维度
        # 消融实验控制参数
        use_freq_id_embedding: bool = True,    # 是否使用频点id embedding
        use_sin_cos_embedding: bool = True,    # 是否使用sin-cos频率编码
        use_moe: bool = True,                  # 是否使用MoE模块
    ):
        super().__init__()

        self.sos_token = sos_token
        self.device = device

        self.vqgan = vqgan
        self.vqgan2 = vqgan2
        self.freq_input = freq_input
        
        # 消融实验控制参数
        self.use_freq_id_embedding = use_freq_id_embedding
        self.use_sin_cos_embedding = use_sin_cos_embedding
        self.use_moe = use_moe
        
        self.transformer = GPT(
            vocab_size=self.vqgan.num_codebook_vectors,
            block_size=block_size,
            n_layer=n_layer,
            n_head=n_head,
            n_embd=n_embd,
            use_moe=use_moe,  # 传递MoE控制参数
        )
        self.pkeep = pkeep
        
        # 根据消融实验参数决定是否创建频点相关模块
        if use_freq_id_embedding or use_sin_cos_embedding:
            # 至少需要一种频点编码时才创建相关模块
            if use_freq_id_embedding:
                self.freq_id_emb = nn.Embedding(n_freq_id, n_embd_id)
            else:
                self.freq_id_emb = None
                
            if use_sin_cos_embedding:
                self.n_embd_phys = n_embd_phys
            else:
                self.n_embd_phys = 0
                
            # 计算总的频点编码维度
            total_freq_embd = 0
            if use_freq_id_embedding:
                total_freq_embd += n_embd_id
            if use_sin_cos_embedding:
                total_freq_embd += n_embd_phys
                
            if total_freq_embd > 0:
                self.freq_proj = nn.Linear(total_freq_embd, n_embd)
            else:
                self.freq_proj = None
        else:
            # 完全禁用频点编码
            self.freq_id_emb = None
            self.n_embd_phys = 0
            self.freq_proj = None

    def get_freq_input(self):
        return self.freq_input

    def freq_sin_cos_encoding(self, freq_value, dim):
        # freq_value: (batch,) float
        # dim: 输出编码维度（必须为偶数）
        device = freq_value.device
        dtype = freq_value.dtype
        D = dim // 2
        # 指数增长的基 [1, 2, 4, ...]
        base = torch.pow(2, torch.arange(D, device=device, dtype=dtype))  # (D,)
        #print('base',base)
        freq_value = freq_value.unsqueeze(1)  # (batch, 1)
        # 2πf*b_i
        arg = 2 * math.pi * freq_value * base  # (batch, D)
        #print('arg',arg)
        sin_part = torch.sin(arg)  # (batch, D)
        #print('sin_part',sin_part)
        cos_part = torch.cos(arg)  # (batch, D)
        #print('cos_part',cos_part)
        pe = torch.cat([sin_part, cos_part], dim=-1)  # (batch, 2D)
        #print('pe',pe)
        return pe  # (batch, dim)

    @torch.no_grad()
    def encode_to_z(self, x: torch.tensor) -> torch.tensor:
        """Processes the input batch ( containing images ) to encoder and returning flattened quantized encodings

        Args:
            x (torch.tensor): the input batch b*c*h*w

        Returns:
            torch.tensor: the flattened quantized encodings
        """
        #print('z', x.shape)
        quant_z, indices, _ = self.vqgan.encode(x)
        indices = indices.view(quant_z.shape[0], -1)
        return quant_z, indices

    def encode_to_z2(self, x: torch.tensor) -> torch.tensor:
        """Processes the input batch ( containing images ) to encoder and returning flattened quantized encodings

        Args:
            x (torch.tensor): the input batch b*c*h*w

        Returns:
            torch.tensor: the flattened quantized encodings
        """
        #print('z2',x.shape)
        quant_z, indices, _ = self.vqgan2.encode(x)
        indices = indices.view(quant_z.shape[0], -1)
        return quant_z, indices

    @torch.no_grad()
    def z_to_image(
        self, indices: torch.tensor, p1: int = 8, p2: int = 8, latent_channels: int = 512
    ) -> torch.Tensor:
        """Returns the decoded image from the indices for the codebook embeddings

        Args:
            indices (torch.tensor): the indices of the vectors in codebook to use for generating the decoder output
            p1 (int, optional): encoding size. Defaults to 16.
            p2 (int, optional): encoding size. Defaults to 16.

        Returns:
            torch.tensor: generated image from decoder
        """
        # print('indices',indices.shape) #[1,64]
        # print('self.vqgan.codebook.codebook(indices)', self.vqgan.codebook.codebook(indices).shape) #[1, 64, 512]
        # print('self.vqgan.codebook.codebook',self.vqgan.codebook.codebook) #Embedding(2048, 512)
        ix_to_vectors = self.vqgan.codebook.codebook(indices).reshape(
            indices.shape[0], p1, p2, latent_channels
        )
        #print('ix_to_vectors',ix_to_vectors.shape) #[1,8,8,512]
        ix_to_vectors = ix_to_vectors.permute(0, 3, 1, 2)
        image = self.vqgan.decode(ix_to_vectors)
        return image

    def forward(self, x:torch.Tensor, y:torch.Tensor, freq_id=None, freq_value=None) -> torch.Tensor:
        """
        transformer model forward pass 
        Args:
            x (torch.tensor): Batch of images
            y (torch.tensor): Batch of images
            freq_id (torch.tensor): (batch,) 频点id
            freq_value (torch.tensor): (batch,) 物理频率float
        """
        # Getting the codebook indices of the image
        _, indices = self.encode_to_z(x)
        _, indices_y = self.encode_to_z2(y) #rgb
        sos_tokens = torch.ones(x.shape[0], 1) * self.sos_token
        sos_tokens = sos_tokens.long().to(self.device)
        mask = torch.bernoulli(
            self.pkeep * torch.ones(indices.shape, device=indices.device)
        )
        mask = mask.round().to(dtype=torch.int64)
        random_indices = torch.randint_like(
            indices, high=self.transformer.config.vocab_size
        )
        new_indices = mask * indices + (1 - mask) * random_indices
        new_indices = torch.cat((sos_tokens, new_indices), dim=1)
        target = indices
        #print("indices shape:", indices.shape) #token
        # ----------------- 频点token构建 -----------------
        if (freq_id is not None and freq_value is not None) and (self.use_freq_id_embedding or self.use_sin_cos_embedding):
            # 构建频点编码
            freq_components = []
            
            if self.use_freq_id_embedding and self.freq_id_emb is not None:
                id_vec = self.freq_id_emb(freq_id)  # (batch, n_embd_id)
                freq_components.append(id_vec)
                
            if self.use_sin_cos_embedding and self.n_embd_phys > 0:
                phys_vec = self.freq_sin_cos_encoding(freq_value, self.n_embd_phys)  # (batch, n_embd_phys)
                freq_components.append(phys_vec)
            
            if freq_components:
                # 确保数据类型一致
                for i in range(1, len(freq_components)):
                    if freq_components[0].dtype != freq_components[i].dtype:
                        freq_components[i] = freq_components[i].to(dtype=freq_components[0].dtype)
                
                freq_token_raw = torch.cat(freq_components, dim=-1)  # (batch, total_freq_embd)
                freq_token = self.freq_proj(freq_token_raw).unsqueeze(1)  # (batch, 1, n_embd)
                
                # ----------------- token embedding拼接 -----------------
                token_emb = self.transformer.tok_emb(indices_y)  # (batch, seq_len, n_embd)
                token_emb = torch.cat([freq_token, token_emb], dim=1)  # (batch, seq_len+1, n_embd)
                logits, _ = self.transformer(None, embeddings=token_emb, freq_token=freq_token)  # freq_token可向下传递
                
                # 调整logits以匹配target的维度 - 移除频点token对应的预测
                # logits: (batch, seq_len+1, vocab_size) -> (batch, seq_len, vocab_size)
                logits = logits[:, 1:, :]  # 移除第一个位置（频点token位置）
            else:
                # 频点编码被禁用，使用原始token
                token_emb = self.transformer.tok_emb(indices_y)  # (batch, seq_len, n_embd)
                logits, _ = self.transformer(None, embeddings=token_emb, freq_token=None)
        else:
            # 兼容老接口：无频点信息时，直接用原始token
            token_emb = self.transformer.tok_emb(indices_y)  # (batch, seq_len, n_embd)
            logits, _ = self.transformer(None, embeddings=token_emb, freq_token=None)
            # logits和target shape天然对齐，无需切片
        
        return logits, target

    def top_k_logits(self, logits: torch.Tensor, k: int) -> torch.Tensor:
        """

        Args:
            logits (torch.Tensor): predictions from the transformer
            k (int): returning k highest values

        Returns:
            torch.Tensor: retuning tensor of same dimension as input keeping the top k entries
        """
        v, ix = torch.topk(logits, k)
        out = logits.clone()
        out[out < v[..., [-1]]] = -float(
            "inf"
        )  # Setting all values except in topk to inf
        return out

    @torch.no_grad()
    def sample(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        steps: int = 256,
        temperature: float = 1.0,
        top_k: int = 100,
    ) -> torch.Tensor:
        """Generating sample indices from the transformer

        Args:
            x (torch.Tensor): the batch of images
            c (torch.Tensor): sos token 
            steps (int, optional): the lenght of indices to generate. Defaults to 256.
            temperature (float, optional): hyperparameter for minGPT model. Defaults to 1.0.
            top_k (int, optional): keeping top k entries. Defaults to 100.

        Returns:
            torch.Tensor: _description_
        """

        self.transformer.eval()

        x = torch.cat((c, x), dim=1)  # Appending sos token
        for k in range(steps):
            logits, _ = self.transformer(x)  # Getting the predicted indices
            logits = (
                logits[:, -1, :] / temperature
            )  # Getting the last prediction and scaling it by temperature

            if top_k is not None:
                logits = self.top_k_logits(logits, top_k)

            probs = F.softmax(logits, dim=-1)

            ix = torch.multinomial(
                probs, num_samples=1
            )  # Note : not sure what's happening here

            x = torch.cat((x, ix), dim=1)

        x = x[:, c.shape[1] :]  # Removing the sos token
        self.transformer.train()
        return x

    @torch.no_grad()
    def log_images(self, x:torch.Tensor):
        """ Generating images using the transformer and decoder. Also uses encoder to complete partial images.   

        Args:
            x (torch.Tensor): batch of images

        Returns:
            Retures the input and generated image in dictionary and in a simple concatenated image
        """
        log = dict()

        _, indices = self.encode_to_z(x) # Getting the indices of the quantized encoding
        sos_tokens = torch.ones(x.shape[0], 1) * self.sos_token
        sos_tokens = sos_tokens.long().to(self.device)

        start_indices = indices[:, : indices.shape[1] // 2]
        sample_indices = self.sample(
            start_indices, sos_tokens, steps=indices.shape[1] - start_indices.shape[1]
        )
        half_sample = self.z_to_image(sample_indices)

        start_indices = indices[:, :0]
        sample_indices = self.sample(start_indices, sos_tokens, steps=indices.shape[1])
        full_sample = self.z_to_image(sample_indices)

        x_rec = self.z_to_image(indices)

        log["input"] = x
        log["rec"] = x_rec
        log["half_sample"] = half_sample
        log["full_sample"] = full_sample

        return log, torch.concat((x, x_rec, half_sample, full_sample))

    def load_checkpoint(self, path):
        """Loads the checkpoint from the given path."""

        self.load_state_dict(torch.load(path, map_location='cpu'))

    def save_checkpoint(self, path):
        """Saves the checkpoint to the given path."""

        torch.save(self.state_dict(), path)

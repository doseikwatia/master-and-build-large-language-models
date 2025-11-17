use core::f64;

use burn::{
    module::Module,
    nn::{Dropout, DropoutConfig, Linear, LinearConfig},
    prelude::Backend,
    tensor::{Bool, Device, Tensor, activation::softmax},
};

#[derive(Module, Debug)]
pub struct SelfAttention<B: Backend> {
    w_query: Linear<B>,
    w_key: Linear<B>,
    w_value: Linear<B>,
}

impl<B: Backend> SelfAttention<B> {
    pub fn new(d_in: usize, d_out: usize, qkv_bias: bool, device: &Device<B>) -> Self {
        let w_query = LinearConfig::new(d_in, d_out)
            .with_bias(qkv_bias)
            .init(device);
        let w_key = LinearConfig::new(d_in, d_out)
            .with_bias(qkv_bias)
            .init(device);
        let w_value = LinearConfig::new(d_in, d_out)
            .with_bias(qkv_bias)
            .init(device);
        Self {
            w_query,
            w_key,
            w_value,
        }
    }

    pub fn forward<const D: usize>(&self, input: Tensor<B, D>) -> Tensor<B, D> {
        let querries = self.w_query.forward(input.clone());
        let keys = self.w_key.forward(input.clone());
        let values = self.w_value.forward(input);

        let d_k: [usize; D] = keys.shape().dims();
        let d_k_norm = (d_k[D - 1] as f64).sqrt();
        let attn_scores = querries.matmul(keys.transpose());
        let attn_weights = softmax(attn_scores / d_k_norm, D - 1);
        attn_weights.matmul(values)
    }
}

#[derive(Module, Debug)]
pub struct CausalAttention<B: Backend, const D: usize> {
    w_query: Linear<B>,
    w_key: Linear<B>,
    w_value: Linear<B>,
    dropout: Dropout,
    mask: Tensor<B, D, Bool>,
}

impl<B: Backend, const D: usize> CausalAttention<B, D> {
    pub fn new(
        d_in: usize,
        d_out: usize,
        context_len: usize,
        dropout: f64,
        qkv_bias: bool,
        device: &Device<B>,
    ) -> Self {
        let w_query = LinearConfig::new(d_in, d_out)
            .with_bias(qkv_bias)
            .init(device);
        let w_key = LinearConfig::new(d_in, d_out)
            .with_bias(qkv_bias)
            .init(device);
        let w_value = LinearConfig::new(d_in, d_out)
            .with_bias(qkv_bias)
            .init(device);
        let dropout = DropoutConfig::new(dropout).init();
        let mask =
            Tensor::<B, 2, Bool>::tril_mask([context_len, context_len], 0, device).unsqueeze::<D>();
        Self {
            w_query,
            w_key,
            w_value,
            dropout,
            mask,
        }
    }

    pub fn forward(&self, input: Tensor<B, D>) -> Tensor<B, D> {
        let querries = self.w_query.forward(input.clone());
        let keys = self.w_key.forward(input.clone());
        let values = self.w_value.forward(input);

        let d_k: [usize; D] = keys.shape().dims();
        let d_k_norm = (d_k[D - 1] as f64).sqrt();
        let attn_scores = querries.matmul(keys.transpose());
        let mask = self.mask.clone();
        let masked_attn_scores = attn_scores.mask_fill(mask, f64::NEG_INFINITY);

        let attn_weights = softmax(masked_attn_scores / d_k_norm, D - 1);
        let drop_attn_weights = self.dropout.forward(attn_weights);
        drop_attn_weights.matmul(values)
    }
}

#[derive(Module, Debug)]
pub struct MultiHeadAttentionWrapper<B: Backend, const D: usize> {
    attentions: Vec<CausalAttention<B, D>>,
}

impl<B: Backend, const D: usize> MultiHeadAttentionWrapper<B, D> {
    pub fn new(
        d_in: usize,
        d_out: usize,
        context_len: usize,
        dropout: f64,
        qkv_bias: bool,
        num_heads: usize,
        device: &Device<B>,
    ) -> Self {
        let attentions = (0..num_heads)
            .map(|_| {
                CausalAttention::<B, D>::new(d_in, d_out, context_len, dropout, qkv_bias, &device)
            })
            .collect();
        Self { attentions }
    }

    pub fn forward(&self, input: Tensor<B, D>) -> Tensor<B, D> {
        let z = self
            .attentions
            .iter()
            .map(|model| model.forward(input.clone()))
            .collect();
        Tensor::cat(z, D - 1)
    }
}

//Optimization
#[derive(Module, Debug)]
pub struct MultiHeadAttention<B: Backend> {
    w_qkv: Linear<B>,
    out_proj: Linear<B>,
    dropout: Dropout,
    mask: Tensor<B, 4, Bool>,
    num_heads: usize,
    head_dim: usize,
}

impl<B: Backend> MultiHeadAttention<B> {
    pub fn new(
        d_in: usize,
        d_out: usize,
        context_len: usize,
        dropout: f64,
        qkv_bias: bool,
        num_heads: usize,
        device: &Device<B>,
    ) -> Self {
        assert!(
            d_out % num_heads == 0,
            "d_out must be divisible by num_heads"
        );
        let head_dim = d_out / num_heads;

        let w_qkv = LinearConfig::new(d_in, d_out * 3)
            .with_bias(qkv_bias)
            .init(device);
        let out_proj = LinearConfig::new(d_out, d_out).init(device);
        let dropout = DropoutConfig::new(dropout).init();
        let mask = Tensor::<B, 2, Bool>::tril_mask([context_len, context_len], 0, device)
            .unsqueeze_dims::<4>(&[0, 0]);
        Self {
            w_qkv,
            out_proj,
            dropout,
            mask,
            num_heads,
            head_dim,
        }
    }

    pub fn forward(&self, input: Tensor<B, 3>) -> Tensor<B, 3> {
        let qkv = self.w_qkv.forward(input);

        let [batch_size, num_tokens, three_d_out] = qkv.shape().dims();
        assert!(three_d_out % 3 == 0, "qkv last dim must be divisible by 3");
        let d_out = three_d_out / 3;

        let qkv_split = qkv.split(d_out, 2);
        let querries = qkv_split.get(0).unwrap().clone(); // [B, T, d_out]
        let keys = qkv_split.get(1).unwrap().clone(); // [B, T, d_out]
        let values = qkv_split.get(2).unwrap().clone(); // [B, T, d_out]

        let num_heads = self.num_heads;
        let head_dim = self.head_dim;

        //splitting
        let querries = querries.reshape([batch_size, num_tokens, num_heads, head_dim]);
        let keys = keys.reshape([batch_size, num_tokens, num_heads, head_dim]);
        let values = values.reshape([batch_size, num_tokens, num_heads, head_dim]);
        //transposing
        let querries = querries.permute([0, 2, 1, 3]);
        let keys = keys.permute([0, 2, 1, 3]);
        let values = values.permute([0, 2, 1, 3]);

        let attn_scores: Tensor<B, 4> = querries.matmul(keys.clone().permute([0, 1, 3, 2]));
        let mask = self
            .mask
            .clone()
            .slice([0..1, 0..1, 0..num_tokens, 0..num_tokens]); // [1,1,T,T]

        let attn_scores = attn_scores.mask_fill(mask, f32::NEG_INFINITY);

        let d_k_sqrt = (head_dim as f32).sqrt();
        let attn_scores = attn_scores.div_scalar(d_k_sqrt);
        let attn_weights = softmax(attn_scores, 3);

        let attn_weights = self.dropout.forward(attn_weights);

        let context_vec = attn_weights.matmul(values).permute([0, 2, 1, 3]);
        let context_vec = context_vec.reshape([batch_size, num_tokens, d_out]);
        self.out_proj.forward(context_vec)
    }
}

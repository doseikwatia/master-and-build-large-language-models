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
    w_query: Linear<B>,
    w_key: Linear<B>,
    w_value: Linear<B>,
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
        let _d_out = num_heads * d_out;
        let head_dim = d_out;
        let w_query = LinearConfig::new(d_in, _d_out)
            .with_bias(qkv_bias)
            .init(device);
        let w_key = LinearConfig::new(d_in, _d_out)
            .with_bias(qkv_bias)
            .init(device);
        let w_value = LinearConfig::new(d_in, _d_out)
            .with_bias(qkv_bias)
            .init(device);
        let dropout = DropoutConfig::new(dropout).init();
        let mask =
            Tensor::<B, 2, Bool>::tril_mask([context_len, context_len], 0, device).unsqueeze::<4>();
        Self {
            w_query,
            w_key,
            w_value,
            dropout,
            mask,
            num_heads,
            head_dim,
        }
    }

    pub fn forward(&self, input: Tensor<B, 3>) -> Tensor<B, 3> {
        let querries = self.w_query.forward(input.clone());
        let keys = self.w_key.forward(input.clone());
        let values = self.w_value.forward(input);

        let [batch_size, num_tokens, _d_out] = keys.shape().dims();
        let num_heads = self.num_heads;
        let head_dim = self.head_dim;
        
        //splitting
        let querries = querries.reshape([batch_size, num_tokens, num_heads, head_dim]);
        let keys = keys.reshape([batch_size, num_tokens, num_heads, head_dim]);
        let values = values.reshape([batch_size, num_tokens, num_heads, head_dim]);
        //transposing 
        let querries = querries.permute([0,2,1,3]);
        let keys = keys.permute([0,2,1,3]);
        let values = values.permute([0,2,1,3]);

        let d_k_norm = (head_dim as f64).sqrt();
        let attn_scores: Tensor<B, 4> = querries.matmul(keys.transpose());
        let mask = self.mask.clone().slice([0..1,0..1,0..num_tokens,0..num_tokens]).repeat(&[batch_size,num_heads,1,1]);
        let masked_attn_scores = attn_scores.mask_fill(mask, f64::NEG_INFINITY);
        let attn_weights = softmax(masked_attn_scores / d_k_norm, 2);
        let drop_attn_weights = self.dropout.forward(attn_weights);

        let tmp_result = drop_attn_weights.matmul(values).permute([0,2,1,3]);
        
        tmp_result.reshape([batch_size, num_tokens, _d_out])
    }
}

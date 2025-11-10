use burn::train::MultiLabelClassificationOutput;
use burn::train::TrainOutput;
use burn::train::TrainStep;
use burn::train::ValidStep;
use burn::{
    module::Module,
    nn::{
        Dropout, DropoutConfig, Embedding, EmbeddingConfig, Gelu, Linear, LinearConfig,
        loss::CrossEntropyLossConfig,
    },
    prelude::Backend,
    tensor::{Device, Int, Tensor, backend::AutodiffBackend},
};

use ch02::GPTBatchItem;
use ch03::MultiHeadAttention;

pub struct GPTConfig {
    pub vocab_size: usize,
    pub context_length: usize,
    pub emb_dim: usize,
    pub n_head: usize,
    pub n_layers: usize,
    pub drop_rate: f64,
    pub qkv_bias: bool,
}

impl Default for GPTConfig {
    fn default() -> Self {
        Self {
            vocab_size: 50_257,
            context_length: 1024,
            emb_dim: 768,
            n_head: 12,
            n_layers: 12,
            drop_rate: 0.1,
            qkv_bias: false,
        }
    }
}

#[derive(Module, Debug)]
pub struct TransformerBlock<B: Backend> {
    att: MultiHeadAttention<B>,
    ff: FeedForward<B>,
    norm1: LayerNorm<B>,
    norm2: LayerNorm<B>,
    drop_shortcut: Dropout,
}

impl<B: Backend> TransformerBlock<B> {
    pub fn new(cfg: &GPTConfig, device: &Device<B>) -> Self {
        let d_in = cfg.emb_dim;
        let d_out = cfg.emb_dim;
        let context_len = cfg.context_length;
        let num_heads = cfg.n_head;
        let dropout = cfg.drop_rate;
        let qkv_bias = cfg.qkv_bias;

        //ensure that d_out is divisible by num_heads
        assert_eq!(d_out % num_heads, 0, "d_out must be divisible by num_heads");

        let att = MultiHeadAttention::new(
            d_in,
            d_out / num_heads,
            context_len,
            dropout,
            qkv_bias,
            num_heads,
            device,
        );
        let ff = FeedForward::<B>::new(cfg.emb_dim, device);
        let norm1 = LayerNorm::<B>::new(cfg.emb_dim, device);
        let norm2 = LayerNorm::<B>::new(cfg.emb_dim, device);
        let drop_shortcut = DropoutConfig::new(cfg.drop_rate).init();
        Self {
            att,
            ff,
            norm1,
            norm2,
            drop_shortcut,
        }
    }
    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let shortcut = x.clone();
        let x = self.norm1.forward(x);
        let x = self.att.forward(x);
        let x = self.drop_shortcut.forward(x);
        let x = x + shortcut;

        let shortcut = x.clone();
        let x = self.norm2.forward(x);
        let x = self.ff.forward(x);
        let x = self.drop_shortcut.forward(x);
        let x = x + shortcut;
        x
    }
}

#[derive(Module, Debug)]
pub struct LayerNorm<B: Backend> {
    eps: f64,
    scale: Tensor<B, 3>,
    shift: Tensor<B, 3>,
}

impl<B: Backend> LayerNorm<B> {
    pub fn new(emb_dim: usize, device: &Device<B>) -> Self {
        let eps = 1e-5;
        let scale = Tensor::<B, 3>::ones([1, 1, emb_dim], device);
        let shift = Tensor::<B, 3>::zeros([1, 1, emb_dim], device);
        Self { eps, scale, shift }
    }
    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let (var, mean) = x.clone().var_mean_bias(2);

        let norm_x = (x - mean) / Tensor::sqrt(var.add_scalar(self.eps));
        (self.scale.clone() * norm_x) + self.shift.clone()
    }
}

#[derive(Module, Debug)]
pub struct FeedForward<B: Backend> {
    fcc_1: Linear<B>,
    fcc_2: Linear<B>,
    act: Gelu,
}

impl<B: Backend> FeedForward<B> {
    pub fn new(emb_dim: usize, device: &Device<B>) -> Self {
        let fcc_1 = LinearConfig::new(emb_dim, 4 * emb_dim).init(device);
        let fcc_2 = LinearConfig::new(4 * emb_dim, emb_dim).init(device);
        let act = Gelu::new();
        Self { fcc_1, fcc_2, act }
    }

    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let x = self.fcc_1.forward(x);
        let x = self.act.forward(x);
        let x = self.fcc_2.forward(x);
        x
    }
}

#[derive(Module, Debug)]
pub struct GPTModel<B: Backend> {
    tok_emb: Embedding<B>,
    pos_emb: Embedding<B>,
    drop_emb: Dropout,
    trf_blocks: Vec<TransformerBlock<B>>,
    final_norm: LayerNorm<B>,
    out_head: Linear<B>,
}

impl<B: Backend> GPTModel<B> {
    pub fn new(cfg: GPTConfig, device: &B::Device) -> Self {
        let tok_emb = EmbeddingConfig::new(cfg.vocab_size, cfg.emb_dim).init(device);
        let pos_emb = EmbeddingConfig::new(cfg.context_length, cfg.emb_dim).init(device);
        let trf_blocks = (0..cfg.n_layers)
            .map(|_| TransformerBlock::new(&cfg, device))
            .collect();
        let final_norm = LayerNorm::new(cfg.emb_dim, device);
        let out_head = LinearConfig::new(cfg.emb_dim, cfg.vocab_size).init(device);
        let drop_emb = DropoutConfig::new(cfg.drop_rate).init();

        Self {
            tok_emb,
            pos_emb,
            drop_emb,
            trf_blocks,
            final_norm,
            out_head,
        }
    }

    pub fn forward(&self, in_idx: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let device = in_idx.device();
        let [_, seq_len] = in_idx.shape().dims();
        let tok_embeds = self.tok_emb.forward(in_idx.clone());
        let pos = Tensor::arange(0..seq_len as i64, &device).unsqueeze::<2>();
        let pos_embeds = self.pos_emb.forward(pos);
        let x = tok_embeds + pos_embeds;
        let x = self.drop_emb.forward(x);
        let x = self
            .trf_blocks
            .iter()
            .fold(x, |acc, layer| layer.forward(acc));
        let x = self.final_norm.forward(x);
        let logits = self.out_head.forward(x);
        logits
    }
    pub fn forward_classification(
        &self,
        inputs: Tensor<B, 2, Int>,
        targets: Tensor<B, 2, Int>,
    ) -> MultiLabelClassificationOutput<B> {
        let outputs = self.forward(inputs);
        let flt_outputs = outputs.clone().flatten::<2>(0, 1);
        let flt_targets = targets.clone().flatten(0, 1);
        let loss = CrossEntropyLossConfig::new()
            .with_logits(true)
            .init(&outputs.device())
            .forward(flt_outputs.clone(), flt_targets.clone());
        let num_classes = outputs.dims()[2];
        MultiLabelClassificationOutput::<B>::new(
            loss,
            flt_outputs,
            flt_targets.one_hot(num_classes),
        )
    }
}

impl<B: AutodiffBackend> TrainStep<GPTBatchItem<B>, MultiLabelClassificationOutput<B>>
    for GPTModel<B>
{
    fn step(&self, batch: GPTBatchItem<B>) -> TrainOutput<MultiLabelClassificationOutput<B>> {
        let item = self.forward_classification(batch.0, batch.1);

        TrainOutput::<MultiLabelClassificationOutput<B>>::new(self, item.loss.backward(), item)
    }
}

impl<B: Backend> ValidStep<GPTBatchItem<B>, MultiLabelClassificationOutput<B>> for GPTModel<B> {
    fn step(&self, batch: GPTBatchItem<B>) -> MultiLabelClassificationOutput<B> {
        self.forward_classification(batch.0, batch.1)
    }
}

use std::fs::File;

use burn::module::Param;
use burn::nn::loss::CrossEntropyLoss;
use burn::tensor::DType;
use burn::tensor::Float;
use burn::tensor::TensorData;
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
use ch02::GPT2_VOCAB_SIZE;
use ch02::GPTBatchItem;
use ch02::PAD_TOKEN;
use ch03::MultiHeadAttention;
use memmap2::MmapOptions;
use safetensors::SafeTensors;

pub struct GPTConfig {
    pub vocab_size: usize,
    pub context_length: usize,
    pub emb_dim: usize,
    pub out_dim: usize,
    pub n_head: usize,
    pub n_layers: usize,
    pub drop_rate: f64,
    pub qkv_bias: bool,
}
impl GPTConfig {
    pub fn small() -> Self {
        Self {
            vocab_size: GPT2_VOCAB_SIZE,
            context_length: 1024,
            emb_dim: 768,
            out_dim: GPT2_VOCAB_SIZE,
            n_head: 12,
            n_layers: 12,
            drop_rate: 0.0,
            qkv_bias: true,
        }
    }
    pub fn medium() -> Self {
        Self {
            vocab_size: GPT2_VOCAB_SIZE,
            context_length: 1024,
            emb_dim: 1024,
            out_dim: GPT2_VOCAB_SIZE,
            n_head: 16,
            n_layers: 24,
            drop_rate: 0.1,
            qkv_bias: true,
        }
    }
}
impl Default for GPTConfig {
    fn default() -> Self {
        GPTConfig::small()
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
            d_out,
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
    scale: Param<Tensor<B, 3>>,
    shift: Param<Tensor<B, 3>>,
}

impl<B: Backend> LayerNorm<B> {
    pub fn new(emb_dim: usize, device: &Device<B>) -> Self {
        let eps = 1e-5;
        let scale = Param::from_tensor(Tensor::<B, 3>::ones([1, 1, emb_dim], device));
        let shift = Param::from_tensor(Tensor::<B, 3>::zeros([1, 1, emb_dim], device));
        Self { eps, scale, shift }
    }
    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let (var, mean) = x.clone().var_mean(2);

        let norm_x = (x - mean) / var.add_scalar(self.eps).sqrt();
        (self.scale.clone().val().mul(norm_x)) + self.shift.clone().val()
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
        let mut x = self.fcc_1.forward(x);
        x = self.act.forward(x);
        x = self.fcc_2.forward(x);
        x
    }
}

#[derive(Module, Debug)]
pub struct GPTModel<B: Backend> {
    pub tok_emb: Embedding<B>,
    pub pos_emb: Embedding<B>,
    pub drop_emb: Dropout,
    pub trf_blocks: Vec<TransformerBlock<B>>,
    pub final_norm: LayerNorm<B>,
    pub out_head: Linear<B>,
    cel: CrossEntropyLoss<B>,
}

impl<B: Backend> GPTModel<B> {
    pub fn new(cfg: &GPTConfig, device: &B::Device) -> Self {
        let tok_emb = EmbeddingConfig::new(cfg.vocab_size, cfg.emb_dim).init(device);
        let pos_emb = EmbeddingConfig::new(cfg.context_length, cfg.emb_dim).init(device);
        let trf_blocks = (0..cfg.n_layers)
            .map(|_| TransformerBlock::new(&cfg, device))
            .collect();
        let final_norm = LayerNorm::new(cfg.emb_dim, device);
        let out_head = LinearConfig::new(cfg.emb_dim, cfg.out_dim).init(device);
        let drop_emb = DropoutConfig::new(cfg.drop_rate).init();
        let cel = CrossEntropyLossConfig::new()
            .with_logits(true)
            .with_pad_tokens(Some(vec![PAD_TOKEN as usize]))
            .init(device);
        Self {
            tok_emb,
            pos_emb,
            drop_emb,
            trf_blocks,
            final_norm,
            out_head,
            cel,
        }
    }

    pub fn forward(&self, in_idx: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let device = in_idx.device();
        let [_, seq_len] = in_idx.shape().dims();
        let tok_embeds = self.tok_emb.forward(in_idx.clone());
        let pos = Tensor::arange(0..seq_len as i64, &device).unsqueeze::<2>();
        let pos_embeds = self.pos_emb.forward(pos);
        let mut x = tok_embeds + pos_embeds;
        x = self.drop_emb.forward(x);
        x = self
            .trf_blocks
            .iter()
            .fold(x, |acc, layer| layer.forward(acc));
        x = self.final_norm.forward(x);
        let logits = self.out_head.forward(x);
        logits
    }

    pub fn forward_classification(
        &self,
        inputs: Tensor<B, 2, Int>,
        targets: Tensor<B, 2, Int>,
    ) -> MultiLabelClassificationOutput<B> {
        let outputs = self.forward(inputs);
        let [num_batch, num_content, num_classes] = outputs.dims();
        let device = outputs.device();
        let mut flt_outputs = outputs.clone().flatten::<2>(0, 1);
        let zeros = Tensor::<B, 2>::zeros([num_batch * num_content, 1], &device);
        flt_outputs = Tensor::cat(vec![flt_outputs, zeros], 1); //adds another class
        let flt_targets = targets.clone().flatten(0, 1);
        let loss = self.cel.forward(flt_outputs.clone(), flt_targets.clone());
        MultiLabelClassificationOutput::<B>::new(
            loss,
            flt_outputs,
            flt_targets.one_hot(num_classes + 1),
        )
    }

    pub fn load_gpt2_safetensor(self, filename: &str, device: &B::Device) -> Self {
        let file = File::open(filename).unwrap();
        let buffer = unsafe { MmapOptions::new().map(&file).unwrap() };
        let params = SafeTensors::deserialize(&buffer).unwrap();
        Self::load_weights_into_gpt(self, &params, device)
    }

    fn get_tensor<const D: usize>(
        tensors: &SafeTensors<'_>,
        tensor_name: &str,
        device: &Device<B>,
    ) -> Tensor<B, D> {
        let tensor = tensors.tensor(tensor_name).unwrap();
        let shape = tensor.shape();
        let data = tensor.data().to_vec();
        let dtype = match tensor.dtype() {
            safetensors::Dtype::BOOL => DType::Bool,
            safetensors::Dtype::U8 => DType::U8,
            safetensors::Dtype::I8 => DType::I8,
            safetensors::Dtype::I16 => DType::I16,
            safetensors::Dtype::U16 => DType::U16,
            safetensors::Dtype::F16 => DType::F16,
            safetensors::Dtype::BF16 => DType::BF16,
            safetensors::Dtype::I32 => DType::I32,
            safetensors::Dtype::U32 => DType::U32,
            safetensors::Dtype::F32 => DType::F32,
            safetensors::Dtype::F64 => DType::F64,
            safetensors::Dtype::I64 => DType::I64,
            safetensors::Dtype::U64 => DType::U64,
            _ => todo!(),
        };
        let tensor_data = TensorData::from_bytes_vec(data, shape, dtype);

        let tensor = Tensor::<B, D, Float>::from_data(tensor_data, &device);
        tensor
    }

    fn load_weights_into_gpt(
        gpt: GPTModel<B>,
        params: &SafeTensors,
        device: &B::Device,
    ) -> GPTModel<B> {
        let mut record = gpt.clone().into_record();

        let tok_emb_weight =
            Param::from_tensor(Self::get_tensor::<2>(&params, "wte.weight", device));
        let pos_emb_weight =
            Param::from_tensor(Self::get_tensor::<2>(&params, "wpe.weight", device));
        let out_head_weight =
            Param::from_tensor(Self::get_tensor::<2>(&params, "wte.weight", device).t());
        let final_norm_scale = Param::from_tensor(
            Self::get_tensor::<1>(&params, "ln_f.weight", device).unsqueeze_dims::<3>(&[0, 0]),
        );
        let final_norm_shift = Param::from_tensor(
            Self::get_tensor::<1>(&params, "ln_f.bias", device).unsqueeze_dims::<3>(&[0, 0]),
        );

        assert_eq!(
            record.tok_emb.weight.shape().dims,
            tok_emb_weight.shape().dims
        );
        assert_eq!(
            record.pos_emb.weight.shape().dims,
            pos_emb_weight.shape().dims
        );

        assert_eq!(
            record.final_norm.scale.shape().dims,
            final_norm_scale.shape().dims
        );

        assert_eq!(
            record.out_head.weight.shape().dims,
            out_head_weight.shape().dims
        );

        record.tok_emb.weight = tok_emb_weight.clone();
        record.pos_emb.weight = pos_emb_weight;

        record.final_norm.scale = final_norm_scale;
        record.final_norm.shift = final_norm_shift;

        record.out_head.weight = out_head_weight;
        record.out_head.bias = None;

        record
            .trf_blocks
            .iter_mut()
            .enumerate()
            .for_each(|(blk_id, block)| {
                //loading norm weights
                let block_norm1_scale = Param::from_tensor(
                    Self::get_tensor::<1>(&params, &format!("h.{blk_id}.ln_1.weight"), device)
                        .unsqueeze_dims::<3>(&[0, 0]),
                );

                let block_norm1_shift = Param::from_tensor(
                    Self::get_tensor::<1>(&params, &format!("h.{blk_id}.ln_1.bias"), device)
                        .unsqueeze_dims::<3>(&[0, 0]),
                );
                let block_norm2_scale = Param::from_tensor(
                    Self::get_tensor::<1>(&params, &format!("h.{blk_id}.ln_2.weight"), device)
                        .unsqueeze_dims::<3>(&[0, 0]),
                );
                let block_norm2_shift = Param::from_tensor(
                    Self::get_tensor::<1>(&params, &format!("h.{blk_id}.ln_2.bias"), device)
                        .unsqueeze_dims::<3>(&[0, 0]),
                );

                assert_eq!(
                    block.norm1.scale.shape().dims,
                    block_norm1_scale.shape().dims
                );
                assert_eq!(
                    block.norm1.shift.shape().dims,
                    block_norm1_shift.shape().dims
                );
                assert_eq!(
                    block.norm2.scale.shape().dims,
                    block_norm2_scale.shape().dims
                );
                assert_eq!(
                    block.norm2.shift.shape().dims,
                    block_norm2_shift.shape().dims
                );

                block.norm1.scale = block_norm1_scale;
                block.norm1.shift = block_norm1_shift;
                block.norm2.scale = block_norm2_scale;
                block.norm2.shift = block_norm2_shift;

                //attention
                let block_att_mask =
                    Self::get_tensor::<4>(&params, &format!("h.{blk_id}.attn.bias"), device)
                        .t()
                        .bool()
                        .into_record();
                //QKV
                let block_att_w_qkv_weight = Param::from_tensor(Self::get_tensor::<2>(
                    &params,
                    &format!("h.{blk_id}.attn.c_attn.weight"),
                    device,
                ));
                //ignoring bias
                let block_att_w_qkv_bias = Some(Param::from_tensor(Self::get_tensor::<1>(
                    &params,
                    &format!("h.{blk_id}.attn.c_attn.bias"),
                    device,
                )));

                assert_eq!(
                    block.att.w_qkv.weight.shape().dims,
                    block_att_w_qkv_weight.shape().dims
                );

                block.att.mask = block_att_mask;

                block.att.w_qkv.weight = block_att_w_qkv_weight;
                block.att.w_qkv.bias = block_att_w_qkv_bias;

                //out proj
                let attn_c_proj_weight = Param::from_tensor(Self::get_tensor::<2>(
                    &params,
                    &format!("h.{blk_id}.attn.c_proj.weight"),
                    device,
                ));
                let attn_c_proj_bias = Some(Param::from_tensor(Self::get_tensor::<1>(
                    &params,
                    &format!("h.{blk_id}.attn.c_proj.bias"),
                    device,
                )));

                assert_eq!(
                    block.att.out_proj.weight.shape().dims,
                    attn_c_proj_weight.shape().dims
                );

                block.att.out_proj.weight = attn_c_proj_weight;
                block.att.out_proj.bias = attn_c_proj_bias;

                //h.N.mlp.c_fc.weight
                let c_fc_weight = Param::from_tensor(Self::get_tensor::<2>(
                    &params,
                    &format!("h.{blk_id}.mlp.c_fc.weight"),
                    device,
                ));
                let c_fc_bias = Some(Param::from_tensor(Self::get_tensor::<1>(
                    &params,
                    &format!("h.{blk_id}.mlp.c_fc.bias"),
                    device,
                )));

                assert_eq!(block.ff.fcc_1.weight.shape().dims, c_fc_weight.shape().dims);

                block.ff.fcc_1.weight = c_fc_weight;
                block.ff.fcc_1.bias = c_fc_bias;

                //h.N.mlp.c_proj.weight
                let mlp_c_proj_weight = Param::from_tensor(Self::get_tensor::<2>(
                    &params,
                    &format!("h.{blk_id}.mlp.c_proj.weight"),
                    device,
                ));
                let mlp_c_proj_bias = Some(Param::from_tensor(Self::get_tensor::<1>(
                    &params,
                    &format!("h.{blk_id}.mlp.c_proj.bias"),
                    device,
                )));

                assert_eq!(
                    block.ff.fcc_2.weight.shape().dims,
                    mlp_c_proj_weight.shape().dims
                );

                block.ff.fcc_2.weight = mlp_c_proj_weight;
                block.ff.fcc_2.bias = mlp_c_proj_bias;
            });

        gpt.load_record(record)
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

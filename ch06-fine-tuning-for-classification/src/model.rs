use burn::{
    Tensor,
    module::Module,
    nn::{
        LinearConfig,
        loss::{CrossEntropyLoss, CrossEntropyLossConfig},
    },
    prelude::Backend,
    tensor::{Int, backend::AutodiffBackend},
    train::MultiLabelClassificationOutput,
};
use burn::train::TrainOutput;
use burn::train::TrainStep;
use burn::train::ValidStep;

use ch02::GPT2_VOCAB_SIZE;
use ch04::{GPTConfig, GPTModel};

use crate::data::SpamBatchItem;

#[derive(Module, Debug)]
pub struct SpamClassifier<B: Backend> {
    gpt_model: GPTModel<B>,
    ce_loss: CrossEntropyLoss<B>,
    n_layers:usize
}

impl<B: Backend> SpamClassifier<B> {
    pub fn new(mut cfg: GPTConfig, device: &B::Device) -> Self {
        let n_layers = cfg.n_layers;
        cfg.out_dim = 2; //ensures that the output head has dimension = 1;
        let gpt_model = GPTModel::new(cfg, device);
        let ce_loss = CrossEntropyLossConfig::new()
            .with_logits(true)
            .init(device);
        Self {
            gpt_model,
            ce_loss,
            n_layers
        }
    }

    pub fn load_gpt2_safetensor(&mut self, filename: &str, device: &B::Device) {
        let out_layer = self.gpt_model.out_head.clone();
        let [d_in, _d_out] = out_layer.weight.shape().dims();
        let _tmp_out_layer = LinearConfig::new(d_in, GPT2_VOCAB_SIZE).init(device);
        self.gpt_model.out_head = _tmp_out_layer;
        let mut gpt_model = self.gpt_model.clone();
        gpt_model = gpt_model.load_gpt2_safetensor(filename, device);
        gpt_model.out_head = out_layer;
        self.gpt_model = gpt_model;
        //freezing weights
        self.gpt_model.pos_emb=self.gpt_model.pos_emb.clone().no_grad();
        self.gpt_model.tok_emb=self.gpt_model.tok_emb.clone().no_grad();
        for b_id in 0..(self.n_layers-1) {
            self.gpt_model.trf_blocks[b_id] = self.gpt_model.trf_blocks[b_id].clone().no_grad();
        }
        
    }
    pub fn forward(&self, input: Tensor<B, 2, Int>) -> Tensor<B, 2> {
        let logits = self.gpt_model.forward(input);
        logits.slice_dim(1, -1).squeeze::<2>()
    }
    pub fn forward_classification(
        &self,
        inputs: Tensor<B, 2, Int>,
        targets: Tensor<B, 2, Int>,
    ) -> MultiLabelClassificationOutput<B> {
        let logits = self.forward(inputs);
        let flt_target = targets.squeeze::<1>();
        let loss = self.ce_loss.forward(logits.clone(), flt_target.clone());
        let num_classes = logits.dims()[1];
        MultiLabelClassificationOutput::new(loss, logits, flt_target.one_hot(num_classes))
    }
}



impl<B: AutodiffBackend> TrainStep<SpamBatchItem<B>, MultiLabelClassificationOutput<B>>
    for SpamClassifier<B>
{
    fn step(&self, batch: SpamBatchItem<B>) -> TrainOutput<MultiLabelClassificationOutput<B>> {
        let output = self.forward_classification(batch.0, batch.1);

        TrainOutput::<MultiLabelClassificationOutput<B>>::new(self, output.loss.backward(), output)
    }
}

impl<B: Backend> ValidStep<SpamBatchItem<B>, MultiLabelClassificationOutput<B>> for SpamClassifier<B> {
    fn step(&self, batch: SpamBatchItem<B>) -> MultiLabelClassificationOutput<B> {
        self.forward_classification(batch.0, batch.1)
    }
}

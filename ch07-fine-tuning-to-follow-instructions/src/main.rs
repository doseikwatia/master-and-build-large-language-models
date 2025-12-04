use burn::{
    backend::{Autodiff, LibTorch, libtorch::LibTorchDevice},
    lr_scheduler::constant::ConstantLr,
    optim::AdamWConfig,
    prelude::Module,
    record::CompactRecorder,
    train::{
        LearnerBuilder, LearningStrategy,
        metric::{HammingScore, LossMetric},
    },
};

use ch04::{GPTConfig, GPTModel};

use crate::data::create_train_validation_dataloaders;

mod data;

#[cfg(test)]
mod data_test;

#[cfg(test)]
mod model_test;

const DEVICE: LibTorchDevice = LibTorchDevice::Cuda(0);
type TorchBackend = LibTorch;
pub type AutodiffTorchBackend = Autodiff<TorchBackend>;
/*
downloaded the pretrained model from
https://huggingface.co/openai-community/gpt2-medium/blob/main/model.safetensors
 */

fn create_artifact_dir(artifact_dir: &str) {
    // Remove existing artifacts before to get an accurate learner summary
    std::fs::remove_dir_all(artifact_dir).ok();
    std::fs::create_dir_all(artifact_dir).ok();
}

fn main() {
    const NUM_EPOCHS: usize = 10;
    const LEARNING_RATE: f64 = 1e-3;
    const SAFETENSOR_FILENAME: &str = "bin/gpt2-medium.safetensors";
    const DATA_FILENAME: &str = "data/instruction-data.json";
    let cfg = GPTConfig::medium();

    println!("**Setting up model**");
    let mut model = GPTModel::<AutodiffTorchBackend>::new(&cfg, &DEVICE)
        .load_gpt2_safetensor(SAFETENSOR_FILENAME, &DEVICE);

    model.pos_emb = model.pos_emb.clone().no_grad();
    model.tok_emb = model.tok_emb.clone().no_grad();
    // let n_layers = cfg.n_layers;
    // for b_id in 0..(n_layers - 20) {
    //     model.trf_blocks[b_id] = model.trf_blocks[b_id].clone().no_grad();
    // }

    println!("**Setting up data**");
    let train_ratio = 0.8;
    let batch_size = 5;
    let num_workers = 0;
    let (dl_train, dl_val) =
        create_train_validation_dataloaders::<AutodiffTorchBackend, TorchBackend>(
            DATA_FILENAME,
            train_ratio,
            batch_size,
            num_workers,
            &DEVICE,
            &DEVICE,
        );

    let ln_train = dl_train.num_items();
    let ln_val = dl_val.num_items();
    let ln_total = ln_train + ln_val;
    println!("Num train data: {ln_train}\nNum val data: {ln_val}\nTotal data {ln_total}");

    //trainer setup
    println!("**Setting traning up**");
    let artifact_dir = "artifact";

    //prep training dir
    create_artifact_dir(artifact_dir);
    let optim = AdamWConfig::new()
        .with_weight_decay(0.1)
        .init::<AutodiffTorchBackend, GPTModel<AutodiffTorchBackend>>();
    let lr_sechduler = ConstantLr::new(LEARNING_RATE);
    let learner = LearnerBuilder::new(artifact_dir)
        .metric_train_numeric(HammingScore::new())
        .metric_valid_numeric(HammingScore::new())
        .metric_train_numeric(LossMetric::new())
        .metric_valid_numeric(LossMetric::new())
        .with_file_checkpointer(CompactRecorder::new())
        .learning_strategy(LearningStrategy::SingleDevice(DEVICE.clone()))
        .grads_accumulation(2)
        .num_epochs(NUM_EPOCHS)
        .summary()
        .build(model, optim, lr_sechduler);

    let result = learner.fit(dl_train, dl_val);
    result
        .model
        .save_file(format!("{artifact_dir}/model"), &CompactRecorder::new())
        .expect("Trained model should be saved successfully");
}

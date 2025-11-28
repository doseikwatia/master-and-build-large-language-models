use burn::{
    backend::{Autodiff,libtorch::{ LibTorch, LibTorchDevice}},
    lr_scheduler::constant::ConstantLr,
    module::Module,
    optim::AdamWConfig,
    record::CompactRecorder,
    train::{
        LearnerBuilder,
        metric::{HammingScore, LossMetric},
    },
};
use ch02::GPT2_VOCAB_SIZE;
use ch04::GPTConfig;

use crate::{data::create_train_validation_dataloaders, model::SpamClassifier};

mod data;
mod model;

#[cfg(test)]
mod data_test;

#[cfg(test)]
mod model_test;

pub type AutodiffBackend = Autodiff<LibTorch>;
pub type Backend = LibTorch;
pub const DEVICE: LibTorchDevice = LibTorchDevice::Cpu;

fn create_artifact_dir(artifact_dir: &str) {
    // Remove existing artifacts before to get an accurate learner summary
    std::fs::remove_dir_all(artifact_dir).ok();
    std::fs::create_dir_all(artifact_dir).ok();
}

fn main() {
    const NUM_EPOCHS: usize = 5;
    const LEARNING_RATE: f64 = 5e-3;
    const SMS_SPAM_COL_FILENAME: &str = "data/SMSSpamCollection";
    const SAFETENSOR_FILENAME: &str = "../ch05-3-load-model-weights/bin/model.safetensors";

    let cfg = GPTConfig::default();
    let mut model = SpamClassifier::<AutodiffBackend>::new(cfg, &DEVICE);
    model.load_gpt2_safetensor(SAFETENSOR_FILENAME, &DEVICE);

    let train_ratio = 0.8;
    let batch_size = 128;
    let max_content_length = None;
    let num_workers = 8;
    let eos = (GPT2_VOCAB_SIZE - 1) as u32;

    let (dl_train, dl_val) = create_train_validation_dataloaders::<AutodiffBackend, Backend>(
        SMS_SPAM_COL_FILENAME,
        train_ratio,
        batch_size,
        max_content_length,
        eos,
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
        .init::<AutodiffBackend, SpamClassifier<AutodiffBackend>>();
    let lr_sechduler = ConstantLr::new(LEARNING_RATE);
    let learner = LearnerBuilder::new(artifact_dir)
        .metric_train_numeric(HammingScore::new())
        .metric_valid_numeric(HammingScore::new())
        .metric_train_numeric(LossMetric::new())
        .metric_valid_numeric(LossMetric::new())
        .with_file_checkpointer(CompactRecorder::new())
        .num_epochs(NUM_EPOCHS)
        .summary()
        .build(model, optim, lr_sechduler);

    let result = learner.fit(dl_train, dl_val);
    result
        .model
        .save_file(format!("{artifact_dir}/model"), &CompactRecorder::new())
        .expect("Trained model should be saved successfully");
}

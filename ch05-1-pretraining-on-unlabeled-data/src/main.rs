use std::fs;

use burn::backend::Candle;
use burn::backend::candle::CandleDevice;
use burn::module::Module;
use burn::train::metric::LossMetric;
use burn::{
    backend::Autodiff,
    lr_scheduler::constant::ConstantLr,
    optim::AdamWConfig,
    record::CompactRecorder,
    train::{LearnerBuilder, metric::HammingScore},
};
use ch02::create_train_validation_dataloaders;
use ch04::{GPTConfig, GPTModel};

type Backend = Autodiff<Candle>;
type VBackend = Candle;
const DEVICE: CandleDevice = CandleDevice::Cpu;

fn create_artifact_dir(artifact_dir: &str) {
    // Remove existing artifacts before to get an accurate learner summary
    std::fs::remove_dir_all(artifact_dir).ok();
    std::fs::create_dir_all(artifact_dir).ok();
}

fn main() {
    const NUM_EPOCHS: usize = 10;
    const LEARNING_RATE: f64 = 0.0004;

    let mut cfg = GPTConfig::default();
    cfg.context_length = 256; //we have less powerful compute resource

    let model = GPTModel::<Backend>::new(&cfg, &DEVICE);
    // println!("{model}");
    //load text string
    println!("**Loading text data**");
    let text = fs::read_to_string("../ch02-working-with-text-data/data/the_verdict.txt")
        .unwrap()
        .replace('\n', "")
        .replace("--", "")
        .replace('\t', "");

    //setting train and validation up dataloaders
    println!("**Setting up train val dataloaders**");
    let train_ratio = 0.8;
    let batch_size = 4;
    let stride = 128;
    let context_length = 256;
    let num_workers = 4;

    let (dl_train, dl_val) = create_train_validation_dataloaders::<Backend, VBackend>(
        text,
        train_ratio,
        batch_size,
        stride,
        context_length,
        num_workers,
        &DEVICE,
        &DEVICE,
    );
    let ln_train = dl_train.num_items();
    let ln_val = dl_val.num_items();
    let ln_total = ln_train + ln_val;
    println!("Num train data: {ln_train}\nNum val data: {ln_val}\nTotal data {ln_total}");

    // let (x, y) = dl_train.iter().next().unwrap();
    // println!("x: {:?}", x.shape());
    // println!("y: {:?}", y.flatten::<1>(0, 1).shape());

    //trainer setup
    println!("**Setting traning up**");
    let artifact_dir = "artifact";

    //prep training dir
    create_artifact_dir(artifact_dir);
    let optim = AdamWConfig::new()
        .with_weight_decay(0.1)
        .init::<Backend, GPTModel<Backend>>();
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

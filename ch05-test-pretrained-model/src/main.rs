use burn::{
    backend::{Candle, candle::CandleDevice},
    module::Module,
    record::{FullPrecisionSettings, NamedMpkFileRecorder, Recorder},
};
use ch04::{GPTConfig, GPTModel, GPTModelRecord, generate_text_simple};
use std::path::PathBuf;

type InferenceBackend = Candle;

fn main() {
    const CONTEXT_LENGTH: usize = 256;
    const MAX_NEW_TOKENS: usize = 10;
    let model_path = PathBuf::from("bin/model.mpk");
    let device = CandleDevice::Cpu;
    let record: GPTModelRecord<InferenceBackend> =
        NamedMpkFileRecorder::<FullPrecisionSettings>::new()
            .load(model_path.into(), &device)
            .expect("Should be able to load the model weights from the provided file");
    
    let mut  cfg = GPTConfig::default();
    cfg.context_length = CONTEXT_LENGTH;

    
    let model = GPTModel::<InferenceBackend>::new(cfg, &device);
    let model = model.load_record(record);

    let text = "Every effort moves you";

    let gen_text = generate_text_simple(model, text, MAX_NEW_TOKENS, CONTEXT_LENGTH, &device);

    println!("generated text: {:?}", gen_text);
}

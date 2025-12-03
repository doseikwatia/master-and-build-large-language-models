use burn::{
    module::Module,
    record::{FullPrecisionSettings,NamedMpkFileRecorder, Recorder},
};

use ch02::{EOS_TOKEN};
use ch04::{GPTConfig, GPTModel, GPTModelRecord, generate_text_simple};

use crate::{
    DEVICE, TorchBackend,
    data::{Entry, InstructionDataset},
};

#[test]
fn test_instruction() {
    let cfg = GPTConfig::medium();
    let model_path = "artifact/model";
    // Load model record on the backend's default device
    let record: GPTModelRecord<TorchBackend> = NamedMpkFileRecorder::<FullPrecisionSettings>::new()
        .load(model_path.into(), &DEVICE)
        .expect("Should be able to load the model weights from the provided file");
    let mut model = GPTModel::<TorchBackend>::new(&cfg, &DEVICE);
    model = model.load_record(record);

    let entry = Entry {
        instruction: "What is the atomic number of oxygen?".into(),
        input: "".into(),
        output: "".into(),
    };
    let instruction: String =InstructionDataset::<TorchBackend>::format_input(&entry)+
    &InstructionDataset::<TorchBackend>::format_response(&entry);

    let text = instruction.as_str();
    let temperature = 0.0;
    let top_k = None;
    let eos_id = Some(EOS_TOKEN as i64);
    let context_size = 1024;
    let max_new_tokens = 64;

    let generated_text = generate_text_simple(
        model,
        text,
        max_new_tokens,
        context_size,
        temperature,
        top_k,
        eos_id,
        &DEVICE,
    );

    println!("{generated_text}");
}

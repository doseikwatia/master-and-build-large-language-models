use burn::{
    module::Module,
    record::{FullPrecisionSettings, NamedMpkFileRecorder, Recorder},
};

use ch02::EOS_TOKEN;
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

    let data = vec![
        Entry {
            instruction: "What is the plural form of 'mouse'?".into(),
            input: "".into(),
            output: "".into(),
        },
        Entry {
            instruction: "Translate the following sentence into French.".into(),
            input: "Where is the nearest restaurant?".into(),
            output: "".into(),
        },
        Entry {
            instruction: "Rewrite the following sentence so that it is in active voice.".into(),
            input: "The cake was baked by Sarah.".into(),
            output: "".into(),
        },
        Entry {
            instruction: "Rewrite the following sentence to remove redundancy.".into(),
            input: "The actual fact is that he was late.".into(),
            output: "".into(),
        },
        Entry {
            instruction: "What is the capital of Indonesia?.".into(),
            input: "".into(),
            output: "".into(),
        },
        Entry {
            instruction: "Edit the following sentence to correct any grammar errors.".into(),
            input: "They was waiting for the bus all day.".into(),
            output: "".into(),
        },
        Entry {
            instruction: "Look up the melting point of iron.".into(),
            input: "".into(),
            output: "".into(),
        },
    ];
    let instructions: Vec<String> = data
        .iter()
        .map(|e| {
            InstructionDataset::<TorchBackend>::format_input(e)
                + &InstructionDataset::<TorchBackend>::format_response(e)
        })
        .collect();
    
    let temperature = 0.0;
    let top_k = None;
    let eos_id = Some(EOS_TOKEN as i64);
    let context_size = 1024;
    let max_new_tokens = 64;

    for (id,instruction) in instructions.iter().enumerate(){
    let text=&instruction;
    let generated_text = generate_text_simple(
        &model,
        text,
        max_new_tokens,
        context_size,
        temperature,
        top_k,
        eos_id,
        &DEVICE,
    );
    let q_num = id+1;
    println!("********({q_num})*********");
    println!("{generated_text}");
    println!("\n\n");
}
}

use burn::backend::{Candle, candle::CandleDevice};
use ch04::{GPTConfig, GPTModel, generate_text_simple};

/*
Weights were downloaded from;
https://huggingface.co/openai-community/gpt2/tree/main
*/

type CBackend = Candle;
const DEVICE: CandleDevice = burn::backend::candle::CandleDevice::Cpu;

fn main() {
    let cfg = GPTConfig::default();
    let model = GPTModel::<CBackend>::new(&cfg, &DEVICE)
        .load_gpt2_safetensor("bin/model.safetensors", &DEVICE);

    let temperature = 1.0;
    let top_k = None;
    let cfg = GPTConfig::default();
    let eos_id = Some(50256);
    let context_size = cfg.context_length;
    let max_new_tokens = 30;
    let text = "Hello, I'm a language model,";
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
    println!("{generated_text}");
}

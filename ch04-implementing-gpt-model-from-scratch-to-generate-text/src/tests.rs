use burn::backend::{Candle, candle::CandleDevice};

use crate::{GPTConfig, GPTModel, generate_text_simple};

type Backend = Candle;

#[test]
fn test_text_generation() {
    //setup
    let cfg = GPTConfig::default();
    let device = CandleDevice::Cpu;
    let max_new_tokens = 25;
    let context_size = cfg.context_length;
    let text = "Hello, how are you doing?";
    let temperature = 0.1;
    let top_k = Some(3);
    let eos_id = Some((cfg.vocab_size-1) as i64);

    //model
    let gpt_model = GPTModel::<Backend>::new(&cfg, &device);

    let gen_text = generate_text_simple(gpt_model, 
        text, 
        max_new_tokens, 
        context_size, temperature,
        top_k,
        eos_id,
        &device);

    println!("generated text: {:?}", gen_text);
}

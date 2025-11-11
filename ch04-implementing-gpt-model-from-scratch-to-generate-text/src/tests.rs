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

    //model
    let gpt_model = GPTModel::<Backend>::new(cfg, &device);

    let gen_text = generate_text_simple(gpt_model, text, max_new_tokens, context_size, &device);

    println!("generated text: {:?}", gen_text);
}

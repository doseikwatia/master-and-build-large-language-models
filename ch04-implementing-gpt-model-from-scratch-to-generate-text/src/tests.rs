use std::fs;

use burn::{
    backend::{LibTorch, libtorch::LibTorchDevice},
    data::dataloader::DataLoaderBuilder
};
use ch02::{GPTBatcher, GPTDataset, Tiktokenizer, Tokenizer};

use crate::{GPTConfig, GPTModel, generate_text_simple};

type Backend = LibTorch;

#[test]
fn test_text_generation() {
    //setup
    let cfg = GPTConfig::default();
    let device = LibTorchDevice::Mps;
    let max_context_length = cfg.context_length;
    let max_gen_token_length = 10;
    let stride = 4;
    let tokenizer = Tiktokenizer::new();
    let text = fs::read_to_string("../ch02-working-with-text-data/data/the_verdict.txt").unwrap();
    let dataset =
        GPTDataset::<Backend>::new(&text, tokenizer, max_context_length, stride, device.clone());
    let batcher = GPTBatcher::new();
    let dataloader = DataLoaderBuilder::new(batcher).batch_size(1).build(dataset);
    let mut iter = dataloader.iter();
    let (batch_input, _) = iter.next().unwrap();
    

    //model
    let gpt_model = GPTModel::<Backend>::new(cfg, &device);

    let out = generate_text_simple(gpt_model, batch_input, max_gen_token_length, max_context_length);
    let tokens = out
        .to_data()
        .to_vec::<i64>()
        .unwrap()
        .iter()
        .map(|t| t.clone() as u32)
        .collect();

    let tokenizer = Tiktokenizer::new();
    let gen_text = tokenizer.decode(tokens);
    println!("generated text: {}", gen_text);
}

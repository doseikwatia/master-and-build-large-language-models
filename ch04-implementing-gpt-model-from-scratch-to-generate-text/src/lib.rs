mod gpt_model;

#[cfg(test)]
mod tests;

use burn::{
    prelude::Backend,
    tensor::{Int, Tensor, activation::softmax},
};
use ch02::{Tiktokenizer, Tokenizer};

pub use crate::gpt_model::*;

pub fn generate_text_simple<B: Backend>(
    model: GPTModel<B>,
    text: &str,
    max_new_tokens: usize,
    context_size: usize,
    device: &B::Device,
) -> String {
    let tokenizer = Tiktokenizer::new();
    let tok_ids_vec = tokenizer.encode(text);
    let tok_ids = Tensor::<B, 1, Int>::from_data(tok_ids_vec.as_slice(), device);
    let tok_ids = tok_ids.unsqueeze::<2>();

    let mut result = tok_ids.clone();
    let cfg = GPTConfig::default();
    for _ in 0..max_new_tokens {
        let idx = result.clone();
        let [n_batch, n_seq] = idx.shape().dims();
        let idx_cond = if n_seq > context_size {
            idx.clone().slice([0..n_batch, n_seq - context_size..n_seq])
        } else {
            idx.clone().slice([0..n_batch, 0..n_seq])
        };
        let logits = model.forward(idx_cond);
        // println!("logits shape: {:?}",logits.clone().dims());
        let logits_dim: [usize; 3] = logits.shape().dims();
        let logits_n_seq = logits_dim[1];
        let logits = logits.slice([
            0..n_batch,
            logits_n_seq - 1..logits_n_seq,
            0..cfg.vocab_size,
        ]);
        let probas = softmax(logits, 2);

        let idx_next = probas.argmax(2).squeeze_dim(0);
        result = Tensor::cat(vec![idx, idx_next], 1);
    }
    let [n_batch, n_seq] = result.shape().dims();
    let result = result.slice([0..n_batch, (n_seq - max_new_tokens)..n_seq]);

    let tokens = result
        .clone()
        .slice([0..1, 0..context_size])
        .squeeze::<1>()
        .to_data()
        .to_vec::<i64>()
        .unwrap()
        .iter()
        .map(|t| t.clone() as u32)
        .collect();

    let gen_text = tokenizer.decode(tokens);
    format!("{text} {gen_text}")
}

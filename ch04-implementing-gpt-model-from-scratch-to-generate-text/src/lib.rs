mod gpt_model;

#[cfg(test)]
mod tests;

use burn::{
    prelude::Backend,
    tensor::{Int, Tensor, activation::softmax},
};

pub use crate::gpt_model::*;

pub fn generate_text_simple<B: Backend>(
    model: GPTModel<B>,
    idx: Tensor<B, 2, Int>,
    max_new_tokens: usize,
    context_size: usize,
) -> Tensor<B, 2, Int> {
    let mut result = idx.clone();
    let cfg = GPTConfig::default();
    for _ in 0..max_new_tokens {
        let idx = result.clone();
        let [n_batch, n_seq] = idx.shape().dims();
        let idx_cond = idx.clone().slice([0..n_batch, n_seq-context_size..n_seq]);
        let logits = model.forward(idx_cond);
        println!("logits shape: {:?}",logits.clone().dims());
        let logits_dim: [usize; 3] = logits.shape().dims();
        let logits_n_seq = logits_dim[1];
        let logits = logits.slice([
            0..n_batch,
            logits_n_seq - 1..logits_n_seq,
            0..cfg.vocab_size,
        ]);
        let probas = softmax(logits, 2);
        let idx_next = probas.argmax(2).squeeze(1);
        result = Tensor::cat(vec![idx, idx_next], 1);
    }
    let  [n_batch, n_seq] = result.shape().dims();
    result.slice([0..n_batch,(n_seq-max_new_tokens)..n_seq])
}

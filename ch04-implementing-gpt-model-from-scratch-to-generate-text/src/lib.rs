mod gpt_model;

#[cfg(test)]
mod tests;

use core::f64;

use burn::{
    prelude::{Backend, ToElement},
    tensor::{Int, Tensor, activation::softmax},
};
use ch02::{Tiktokenizer, Tokenizer};
use rand::{
    distr::{Distribution, weighted::WeightedIndex},
    rng,
};

pub use crate::gpt_model::*;

pub fn generate_text_simple<B: Backend>(
    model: GPTModel<B>,
    text: &str,
    max_new_tokens: usize,
    context_size: usize,
    temperature: f64,
    top_k: Option<usize>,
    eos_id: Option<i64>,
    device: &B::Device,
) -> String {
    let tokenizer = Tiktokenizer::new();
    let tok_ids_vec = tokenizer.encode(text);
    let tok_ids = Tensor::<B, 1, Int>::from_data(tok_ids_vec.as_slice(), device);
    let [prompt_len] = tok_ids.shape().dims();
    let tok_ids = tok_ids.unsqueeze_dim::<2>(0); //[batch,seq]

    let mut result = tok_ids;

    for _ in 0..max_new_tokens {
        let [n_batch, n_seq] = result.shape().dims();
        let start = n_seq.saturating_sub(context_size);
        let idx = result.clone().slice([0..n_batch, start..n_seq]);

        let logits = model.forward(idx);
        let [_b, cur_len, vocab] = logits.shape().dims();
        let mut logits = logits.slice([0..1, (cur_len - 1)..cur_len, 0..vocab]);

        if let Some(mut top_k) = top_k {
            if top_k == 0 {
                top_k = 1;
            }
            if top_k > vocab {
                top_k = vocab;
            }

            let top_logits = logits.clone().topk(top_k, 2);
            let min_val = top_logits.min_dim(2);
            let mask = logits.clone().lower(min_val);
            logits = logits.mask_fill(mask, f32::NEG_INFINITY);
        }
        let idx_next = if temperature > 0.0 {
            let logits = logits.div_scalar(temperature);
            let probas = softmax(logits, 2);
            multinomial_3d(probas)
        } else {
            logits.argmax(2).squeeze_dim(0)
        };

        //handle EOS token
        if let Some(eos) = eos_id {
            let stop = idx_next.clone().equal_elem(eos).any().into_scalar().to_bool();
            if stop {
                break;
            }
        }
        result = Tensor::cat(vec![result, idx_next], 1);
    }
    let [n_batch, n_seq] = result.shape().dims();
    let result = result.slice([0..n_batch, prompt_len..n_seq]);

    let tokens = result
        .clone()
        .squeeze::<1>()
        .to_data()
        .to_vec::<i64>()
        .unwrap()
        .iter()
        .map(|t| t.clone() as u32)
        .collect();

    let gen_text = tokenizer.decode(tokens);
    format!("{text}{gen_text}")
}

/// Sample from a probability tensor like PyTorch's multinomial
pub fn multinomial_3d<B: Backend>(probs: Tensor<B, 3>) -> Tensor<B, 2, Int> {
    let device = probs.device();
    let [batch_size, context_len, _vocab_size] = probs.dims();
    let mut result = Tensor::<B, 2, Int>::empty([batch_size, context_len], &device);
    // Flatten data to make it easy to slice

    let mut t_rng = rng();

    for batch_id in 0..batch_size {
        let batch_idx = Tensor::from_ints([batch_id], &device);
        let batch = probs.clone().select(0, batch_idx).squeeze_dim::<2>(0);
        for context_id in 0..context_len {
            let context_idx = Tensor::from_ints([context_id], &device);
            let slice = batch
                .clone()
                .select(0, context_idx)
                .squeeze_dim::<1>(0)
                .to_data()
                .to_vec::<f32>()
                .unwrap();

            // Weighted sampling for each token position
            let dist = WeightedIndex::new(slice).expect("Invalid probability distribution");
            let value = dist.sample(&mut t_rng);

            let index = Tensor::<B, 1, Int>::from_ints([value], &device).unsqueeze();
            result = result.slice_assign([batch_id, context_id], index);
        }
    }
    result
}

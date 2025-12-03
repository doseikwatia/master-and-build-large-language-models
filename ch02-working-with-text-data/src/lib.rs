use burn::{
    data::{dataloader::DataLoaderBuilder, dataset::Dataset},
    prelude::Backend,
    tensor::backend::AutodiffBackend,
};
use rand::seq::SliceRandom;
use rand::thread_rng;
use std::{fs, io::Write, sync::Arc};
use thiserror::Error;

mod data;
#[cfg(test)]
mod tests;

pub use data::*;
pub const GPT2_VOCAB_SIZE: usize = 50_257;
pub const EOS_TOKEN: u32 = (GPT2_VOCAB_SIZE -1)as u32 ;
pub const PAD_TOKEN: u32 = GPT2_VOCAB_SIZE as u32;

#[derive(Debug, Error)]
pub enum LibError {
    #[error("network error: {0}")]
    Network(#[from] reqwest::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

pub async fn fetch_text_document(url: &str, filename: &str) -> Result<(), LibError> {
    let response = reqwest::get(url).await?;

    let content = response.bytes().await?;
    let mut file = fs::File::create(filename)?;
    file.write_all(&content)?;
    Ok(())
}

pub fn create_train_validation_dataloaders<T: AutodiffBackend, V: Backend>(
    text: String,
    train: f32,
    batch_size: usize,
    stride: usize,
    context_length: usize,
    num_workers: usize,
    t_device: &T::Device,
    v_device: &V::Device,
) -> (GPTSubDataLoader<T>, GPTSubDataLoader<V>) {
    let t_tokenizer = Tiktokenizer::new();
    let v_tokenizer = Tiktokenizer::new();
    let t_dataset = Arc::new(GPTDataset::<T>::new(
        &text,
        t_tokenizer,
        context_length,
        stride,
        t_device.clone(),
    ));
    let v_dataset = Arc::new(GPTDataset::<V>::new(
        &text,
        v_tokenizer,
        context_length,
        stride,
        v_device.clone(),
    ));
    let n_data = t_dataset.len();
    let mut indices: Vec<usize> = (0..n_data).collect();
    let mut rng = thread_rng();
    indices.shuffle(&mut rng);
    let n_train = ((n_data as f32) * train).floor() as usize;
    let (idx_train, idx_val) = indices.split_at(n_train);
    let sub_train = SubsetDataset::<T>::new(t_dataset.clone(), idx_train.to_vec());
    let sub_val = SubsetDataset::<V>::new(v_dataset.clone(), idx_val.to_vec());
    let dl_train = DataLoaderBuilder::new(GPTBatcher::new())
        .batch_size(batch_size)
        .set_device(t_device.clone())
        .num_workers(num_workers)
        .build(sub_train);
    let dl_val = DataLoaderBuilder::new(GPTBatcher::new())
        .batch_size(batch_size)
        .set_device(v_device.clone())
        .num_workers(num_workers)
        .build(sub_val);

    (dl_train, dl_val)
}

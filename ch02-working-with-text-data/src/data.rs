use std::{marker::PhantomData, sync::Arc};

use burn::{
    data::{
        dataloader::{DataLoader, batcher::Batcher},
        dataset::Dataset,
    },
    module::Module,
    nn::{Embedding, EmbeddingConfig},
    prelude::Backend,
    tensor::{Device, Int, Tensor},
};
use tiktoken_rs::{CoreBPE, r50k_base};

pub trait Tokenizer<T> {
    fn encode(&self, text: &str) -> Vec<T>;
    fn decode(&self, tokens: Vec<T>) -> String;
}

pub struct Tiktokenizer {
    bpe: CoreBPE,
}
impl Tiktokenizer {
    pub fn new() -> Self {
        let bpe = r50k_base().unwrap();
        Self { bpe }
    }
}

impl Tokenizer<u32> for Tiktokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        self.bpe.encode_with_special_tokens(text)
    }

    fn decode(&self, tokens: Vec<u32>) -> String {
        self.bpe.decode(tokens).unwrap()
    }
}

pub type GPTDatasetItem<B> = (Tensor<B, 1, Int>, Tensor<B, 1, Int>);
pub type GPTSubDataLoader<B> = Arc<dyn DataLoader<B, (Tensor<B, 2, Int>, Tensor<B, 2, Int>)>>;
pub type GPTBatchItem<B> = (Tensor<B, 2, Int>, Tensor<B, 2, Int>);

pub struct GPTDataset<B>
where
    B: Backend,
{
    tokens: Vec<u32>,
    max_context_length: usize,
    stride: usize,
    device: Device<B>,
}

impl<B> GPTDataset<B>
where
    B: Backend,
{
    pub fn new(
        text: &str,
        tokenizer: Tiktokenizer,
        max_context_length: usize,
        stride: usize,
        device: Device<B>,
    ) -> Self {
        let tokens = tokenizer.encode(text);
        Self {
            tokens,
            max_context_length,
            stride,
            device,
        }
    }
}

impl<B> Dataset<GPTDatasetItem<B>> for GPTDataset<B>
where
    B: Backend,
{
    fn get(&self, index: usize) -> Option<GPTDatasetItem<B>> {
        let start = index * self.stride;
        let end = start + self.max_context_length;
        if end + 1 > self.tokens.len() {
            None
        } else {
            let x = &self.tokens[start..end];
            let y = &self.tokens[(start+1)..(end + 1)];
            let input = Tensor::<B, 1, Int>::from_data(x, &self.device);
            let target = Tensor::<B, 1, Int>::from_data(y, &self.device);
            Some((input, target))
        }
    }

    fn len(&self) -> usize {
        let token_len = self.tokens.len();
        token_len.saturating_sub(self.max_context_length) / self.stride
    }
}

#[derive(Clone)]
pub struct GPTBatcher<B: Backend> {
    _phantom: PhantomData<B>,
}
impl<B: Backend> GPTBatcher<B> {
    pub fn new() -> Self {
        Self {
            _phantom: PhantomData::default(),
        }
    }
}
impl<B: Backend> Batcher<B, GPTDatasetItem<B>, GPTBatchItem<B>> for GPTBatcher<B> {
    fn batch(
        &self,
        items: Vec<GPTDatasetItem<B>>,
        _device: &<B as Backend>::Device,
    ) -> GPTBatchItem<B> {
        let (xs, ys): (Vec<_>, Vec<_>) = items.into_iter().unzip();
        let x_batch = Tensor::stack(xs, 0);
        let y_batch = Tensor::stack(ys, 0);
        (x_batch, y_batch)
    }
}

#[derive(Module, Debug)]
pub struct InputEmbedding<B: Backend> {
    pos_embedding: Embedding<B>,
    tok_embedding: Embedding<B>,
}

impl<B: Backend> InputEmbedding<B> {
    pub fn new(n_vocab: usize, n_context: usize, n_dim: usize, device: &Device<B>) -> Self {
        let pos_embedding_config = EmbeddingConfig::new(n_context, n_dim);
        let tok_embedding_config = EmbeddingConfig::new(n_vocab, n_dim);
        let pos_embedding = pos_embedding_config.init(device);
        let tok_embedding = tok_embedding_config.init(device);
        Self {
            pos_embedding,
            tok_embedding,
        }
    }

    /// Normal method added to a struct.
    pub fn forward(&self, input: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let [_, n_context] = input.shape().dims();
        let device = input.device();
        let pos = Tensor::arange(0..n_context as i64, &device).unsqueeze::<2>();
        let pos_emb = self.pos_embedding.forward(pos);
        let tok_emb = self.tok_embedding.forward(input);
        pos_emb + tok_emb
    }
}

#[derive(Clone)]
pub struct SubsetDataset<B: Backend> {
    dataset: Arc<GPTDataset<B>>,
    indices: Vec<usize>,
}

impl<'a, B: Backend> SubsetDataset<B> {
    pub fn new(dataset: Arc<GPTDataset<B>>, indices: Vec<usize>) -> Self {
        Self { dataset, indices }
    }
}

impl<'a, B: Backend> Dataset<GPTDatasetItem<B>> for SubsetDataset<B> {
    fn get(&self, index: usize) -> Option<GPTDatasetItem<B>> {
        let idx = self.indices[index];
        self.dataset.get(idx)
    }

    fn len(&self) -> usize {
        self.indices.len()
    }
}

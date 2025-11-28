use std::{
    collections::HashMap,
    fs::File,
    io::{BufRead, BufReader},
    marker::PhantomData,
    sync::Arc,
};

use burn::{
    Tensor,
    data::{dataloader::{DataLoader, DataLoaderBuilder, batcher::Batcher}, dataset::Dataset},
    prelude::Backend,
    tensor::{Int, backend::AutodiffBackend},
};
use ch02::{Tiktokenizer, Tokenizer};
use rand::seq::SliceRandom;

pub const SPAM: &str = "spam";
pub const HAM: &str = "ham";

//type defenitions
pub type SpamDatasetItem<B> = (Tensor<B, 1, Int>, Tensor<B, 1, Int>);
pub type SpamBatchItem<B> = (Tensor<B, 2, Int>, Tensor<B, 2, Int>);
pub type SpamDataLoader<B> = Arc<dyn DataLoader<B, SpamBatchItem<B>>>;

//structures
pub struct SpamDataset<B: Backend> {
    max_content_length: usize,
    data: Vec<(Vec<u32>, u8)>,
    eos: u32,
    device: B::Device,
}

impl<B: Backend> SpamDataset<B> {
    pub fn new(
        filename: &str,
        max_content_length: Option<usize>,
        eos: u32,
        device: &B::Device,
    ) -> Self {
        let tokenizer = Tiktokenizer::new();
        let file = File::open(filename).expect("Should be able to open the file");
        let mut reader = BufReader::new(file);
        let mut line_buffer = String::new();
        let mut data_max_content_length = 0;
        let mut spam_data: Vec<(Vec<u32>, u8)> = vec![];
        let mut ham_data: Vec<(Vec<u32>, u8)> = vec![];
        while let Ok(line_length) = reader.read_line(&mut line_buffer) {
            if line_length == 0 {
                break;
            }
            let line_split: Vec<&str> = line_buffer.splitn(2, '\t').collect();
            if line_split.len() != 2 {
                eprintln!("split did not yield 2 parts. {line_buffer}");
                continue;
            }
            let label = line_split.get(0).expect("Expects label");
            let message = line_split.get(1).expect("Expects message");
            let tokens = tokenizer.encode(message);
            let token_length = tokens.len();
            if data_max_content_length < token_length {
                data_max_content_length = token_length;
            }
            match *label {
                HAM  => ham_data.push((tokens, 0)),
                SPAM => spam_data.push((tokens, 1)),
                _ => panic!("unexpected label encounered"),
            };
            line_buffer.clear();
        }
        let max_content_length = match max_content_length {
            Some(value) => value,
            None => data_max_content_length,
        };
        let device = device.clone();
        if spam_data.len() < ham_data.len(){
            ham_data.truncate(spam_data.len());
        }else {
            spam_data.truncate(ham_data.len());
        }
        spam_data.extend(ham_data);
        let data = spam_data;
        Self {
            max_content_length,
            data,
            eos,
            device,
        }
    }
}

impl<B: Backend> Dataset<SpamDatasetItem<B>> for SpamDataset<B> {
    fn get(&self, index: usize) -> Option<SpamDatasetItem<B>> {
        assert!(index < self.data.len());
        let (tokens, label) = self.data.get(index).unwrap();
        let label_tnsr = Tensor::from_ints([*label], &self.device);
        let token_tnsr: Tensor<B, 1, Int> = Tensor::from_ints(tokens.as_slice(), &self.device);
        let token_len = tokens.len();
        let pad_size = self.max_content_length.saturating_sub(token_len);
        let padded_token_tnsr = token_tnsr
            .unsqueeze::<2>()
            .pad((0, pad_size, 0, 0), self.eos)
            .squeeze()
            .slice([0..self.max_content_length]);
        Some((padded_token_tnsr, label_tnsr))
    }

    fn len(&self) -> usize {
        self.data.len()
    }
}

#[derive(Clone)]
pub struct SpamBatcher<B: Backend> {
    _phantom: PhantomData<B>,
}
impl<B: Backend> SpamBatcher<B> {
    pub fn new() -> Self {
        Self {
            _phantom: PhantomData::default(),
        }
    }
}
impl<B: Backend> Batcher<B, SpamDatasetItem<B>, SpamBatchItem<B>> for SpamBatcher<B> {
    fn batch(
        &self,
        items: Vec<SpamDatasetItem<B>>,
        _device: &<B as Backend>::Device,
    ) -> SpamBatchItem<B> {
        let (xs, ys): (Vec<_>, Vec<_>) = items.into_iter().unzip();
        let x_batch = Tensor::stack(xs, 0);
        let y_batch = Tensor::stack(ys, 0);
        (x_batch, y_batch)
    }
}



pub fn create_train_validation_dataloaders<T: AutodiffBackend, V: Backend>(
    filename: &str,
    train: f32,
    batch_size: usize,
    max_content_length: Option<usize>,
    eos: u32,
    num_workers: usize,
    t_device: &T::Device,
    v_device: &V::Device,
) -> (SpamDataLoader<T>, SpamDataLoader<V>) {
    let t_dataset = Arc::new(SpamDataset::<T>::new(
        filename,
        max_content_length,
        eos,
        t_device,
    ));
    let v_dataset = Arc::new(SpamDataset::<V>::new(
        filename,
        max_content_length,
        eos,
        v_device,
    ));
    let n_data = t_dataset.len();
    let mut indices: Vec<usize> = (0..n_data).collect();
    let mut rng = rand::rng();
    indices.shuffle(&mut rng);
    let n_train = ((n_data as f32) * train).floor() as usize;

    //create hash to determine whether entries belong to train or val dataset
    let (idx_train, idx_val) = indices.split_at(n_train);
    let train_hash: HashMap<usize, bool> = idx_train.iter().map(|i| (i.clone(), true)).collect();
    let val_hash: HashMap<usize, bool> = idx_val.iter().map(|i| (i.clone(), true)).collect();

    let train_data = t_dataset
        .data
        .iter()
        .enumerate()
        .filter(|(i, _d)| *train_hash.get(i).unwrap_or(&false))
        .map(|(_, d)| d.clone())
        .collect();
    let val_data = v_dataset
        .data
        .iter()
        .enumerate()
        .filter(|(i, _d)| *val_hash.get(i).unwrap_or(&false))
        .map(|(_, d)| d.clone())
        .collect();


    let sub_train = SpamDataset::<T> {
        data: train_data,
        eos: eos,
        device: t_device.clone(),
        max_content_length: t_dataset.max_content_length,
    };

    let sub_val =SpamDataset::<V> {
        data: val_data,
        eos: eos,
        device: v_device.clone(),
        max_content_length: v_dataset.max_content_length,
    };

    let dl_train = DataLoaderBuilder::new(SpamBatcher::new())
        .batch_size(batch_size)
        .set_device(t_device.clone())
        .num_workers(num_workers)
        .shuffle(123)
        .build(sub_train);
    let dl_val = DataLoaderBuilder::new(SpamBatcher::new())
        .batch_size(batch_size)
        .set_device(v_device.clone())
        .num_workers(num_workers)
        .shuffle(123)
        .build(sub_val);

    (dl_train, dl_val)
}

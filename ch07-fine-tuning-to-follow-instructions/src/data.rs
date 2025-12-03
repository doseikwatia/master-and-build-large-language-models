use std::{collections::HashMap, fs::File, marker::PhantomData, sync::Arc};

use burn::{
    Tensor,
    data::{
        dataloader::{DataLoader, DataLoaderBuilder, batcher::Batcher},
        dataset::Dataset,
    },
    prelude::Backend,
    tensor::{Device, Int, backend::AutodiffBackend, s},
};
use ch02::{EOS_TOKEN, PAD_TOKEN, Tiktokenizer, Tokenizer};
use rand::seq::SliceRandom as _;
use serde::{Deserialize, Serialize};

type InstructionDatasetItem<B> = Tensor<B, 1, Int>;
pub type InstructionBatchItem<B> = (Tensor<B, 2, Int>, Tensor<B, 2, Int>);
pub type InstructionDataLoader<B> = Arc<dyn DataLoader<B, InstructionBatchItem<B>>>;


#[derive(Serialize, Deserialize, Debug)]
pub struct Entry {
    pub instruction: String,
    pub input: String,
    pub output: String,
}

pub struct InstructionDataset<B: Backend> {
    data: Vec<InstructionDatasetItem<B>>,
}

impl<B: Backend> InstructionDataset<B> {
    pub fn new(filename: &str, device: &Device<B>) -> Self {
        let file = File::open(filename).expect("Has to open file");
        let entries =
            serde_json::from_reader::<File, Vec<Entry>>(file).expect("Has to be decoded as json");
        let tokenizer = Tiktokenizer::new();
        let data = entries
            .iter()
            .map(|e| {
                let input = Self::format_input(&e);
                let output = Self::format_response(&e);
                let data = input + output.as_str();
                let x = tokenizer.encode(data.as_str());
                Tensor::from_ints(x.as_slice(), device)
            })
            .collect();
        Self { data }
    }
    pub fn format_input(entry: &Entry) -> String {
        let instruction = entry.instruction.as_str();
        let input = entry.input.as_str();
        format!(
            r#"Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input}"#
        )
    }
    pub fn format_response(entry: &Entry) -> String {
        let output = entry.output.as_str();
        format!("\n\n### Response:\n{output}")
    }
}

impl<B: Backend> Dataset<InstructionDatasetItem<B>> for InstructionDataset<B> {
    fn get(&self, index: usize) -> Option<InstructionDatasetItem<B>> {
        assert!(index < self.data.len());
        let data = self.data.get(index).unwrap().clone();
        Some(data)
    }

    fn len(&self) -> usize {
        self.data.len()
    }
}

#[derive(Clone)]
pub struct InstructionBatcher<B: Backend> {
    _phantom: PhantomData<B>,
}
impl<B: Backend> InstructionBatcher<B> {
    pub fn new() -> Self {
        Self {
            _phantom: PhantomData::default(),
        }
    }
}

impl<B: Backend> Batcher<B, InstructionDatasetItem<B>, InstructionBatchItem<B>>
    for InstructionBatcher<B>
{
    fn batch(
        &self,
        items: Vec<InstructionDatasetItem<B>>,
        _device: &<B as Backend>::Device,
    ) -> InstructionBatchItem<B> {
        let lengths: Vec<usize> = items
            .iter()
            .map(|t| {
                let dim: [usize; 1] = t.shape().dims();
                dim[0] - 1
            })
            .collect();
        let max_length = lengths.iter().max().unwrap().clone();
        let x_items = items
            .iter()
            .zip(lengths.iter())
            .map(|(i, l)| {
                i.clone()
                    .slice(s!(0..))
                    .unsqueeze::<2>()
                    .pad((0, max_length - l, 0, 0), EOS_TOKEN)
                    .squeeze::<1>()
            })
            .collect();
        let y_items = items
            .iter()
            .zip(lengths.iter())
            .map(|(i, l)| {
                i.clone()
                    .slice(s!(1..))
                    .unsqueeze::<2>()
                    .pad((0, 1, 0, 0), EOS_TOKEN)
                    .pad((0, max_length - l, 0, 0), PAD_TOKEN)
                    .squeeze::<1>()
            })
            .collect();
        let x_batch = Tensor::stack(x_items, 0);
        let y_batch = Tensor::stack(y_items, 0);
        (x_batch, y_batch)
    }
}


pub fn create_train_validation_dataloaders<T: AutodiffBackend, V: Backend>(
    filename: &str,
    train: f32,
    batch_size: usize,
    num_workers: usize,
    t_device: &T::Device,
    v_device: &V::Device,
) -> (InstructionDataLoader<T>, InstructionDataLoader<V>) {
    let t_dataset = Arc::new(InstructionDataset::<T>::new(
        filename,
        t_device,
    ));
    let v_dataset = Arc::new(InstructionDataset::<V>::new(
        filename,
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

    let sub_train = InstructionDataset::<T> {
        data: train_data,
    };

    let sub_val =InstructionDataset::<V> {
        data: val_data,
    };


    let dl_train = DataLoaderBuilder::new(InstructionBatcher::new())
        .batch_size(batch_size)
        .set_device(t_device.clone())
        .num_workers(num_workers)
        .shuffle(123)
        .build(sub_train);
    let dl_val = DataLoaderBuilder::new(InstructionBatcher::new())
        .batch_size(batch_size)
        .set_device(v_device.clone())
        .num_workers(num_workers)
        .shuffle(123)
        .build(sub_val);

    (dl_train, dl_val)


}
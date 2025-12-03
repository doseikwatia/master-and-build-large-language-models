use burn::{
    backend::{LibTorch, libtorch::LibTorchDevice},
    data::{dataloader::DataLoaderBuilder, dataset::Dataset}
};

use crate::data::{InstructionBatcher, InstructionDataset};

type BACKEND = LibTorch;
const DEVICE: LibTorchDevice = LibTorchDevice::Cpu;
const FILENAME: &str = "data/instruction-data.json";

#[test]
fn test_instruction_dataset() {
    let dataset = InstructionDataset::<BACKEND>::new(FILENAME, &DEVICE);
    let length = dataset.len();
    let item = dataset.get(0).unwrap();
    assert_eq!(length, 1100, "Has to load all entries");
    println!("{item}");
}

#[test]
fn test_dataloader() {
    let batch_size = 5;
    let dataset = InstructionDataset::<BACKEND>::new(FILENAME, &DEVICE);
    let batcher = InstructionBatcher::new();
    let dataloader = DataLoaderBuilder::new(batcher)
        .batch_size(batch_size)
        .build(dataset);
    let(input,target)=dataloader.iter().next().unwrap();
    println!("Input:\n{input}");
    println!("Output:\n{target}");
}

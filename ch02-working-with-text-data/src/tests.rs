use std::fs;

use burn::{
    backend::{NdArray, ndarray::NdArrayDevice::Cpu},
    data::{dataloader::DataLoaderBuilder, dataset::Dataset},
    nn::EmbeddingConfig,
    tensor::{Int, Tensor},
};

use crate::{
    InputEmbedding,
    data::{GPTBatcher, GPTDataset, Tiktokenizer, Tokenizer},
    fetch_text_document,
};

#[tokio::test]
async fn test_fetch_text_document() {
    let url = "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch02/01_main-chapter-code/the-verdict.txt";
    let filename = "data/the_verdict.txt";
    let result = fetch_text_document(url, filename).await;
    assert!(result.is_ok());
}

#[test]
fn test_tiktokenizer() {
    let tokenizer = Tiktokenizer::new();
    let tokens = tokenizer.encode("Hello World.");
    //got the output from https://tiktokenizer.vercel.app/
    let expected_tokens = [15496, 2159, 13].to_vec();
    assert_eq!(tokens.len(), 3);
    assert_eq!(tokens, expected_tokens);
}

#[test]
fn test_dataset() {
    //setup
    let max_context_length = 4;
    let stride = 1;
    let tokenizer = Tiktokenizer::new();
    let text = fs::read_to_string("data/the_verdict.txt").unwrap();
    let device = Cpu;
    let dataset =
        GPTDataset::<NdArray>::new(&text, tokenizer, max_context_length, stride, device.clone());
    let expected = Tensor::<NdArray, 1, Int>::from_data([40, 367, 2885, 1464, 1807], &device);
    //tests
    let (input, target) = dataset.get(0).unwrap();
    let input_is_correct = input
        .equal(expected.clone().slice(..max_context_length))
        .all()
        .into_scalar();
    let target_is_correct = target
        .equal(expected.clone().slice(-1..))
        .all()
        .into_scalar();

    assert!(input_is_correct);
    assert!(target_is_correct);
}

#[test]
fn test_dataloader() {
    //setup
    let max_context_length = 4;
    let stride = 4;
    let tokenizer = Tiktokenizer::new();
    let text = fs::read_to_string("data/the_verdict.txt").unwrap();
    let device = Cpu;
    let dataset =
        GPTDataset::<NdArray>::new(&text, tokenizer, max_context_length, stride, device.clone());
    let batcher = GPTBatcher::new();
    let dataloader = DataLoaderBuilder::new(batcher).batch_size(5).build(dataset);
    let mut iter = dataloader.iter();
    let (bx, by) = iter.next().unwrap();
    //tests
    let expected = Tensor::<NdArray, 1, Int>::from_data(
        [
            40, 367, 2885, 1464, 1807, 3619, 402, 271, 10899, 2138, 257, 7026, 15632, 438, 2016, 257, 922, 5891, 1576, 438, 568, 340, 373, 645, 1049, 5975, 284, 502, 284, 3285, 326, 11, 287, 262, 6001, 286, 465, 13476, 11, 339, 550, 5710, 465, 12036, 11, 6405, 257, 5527, 27075, 11, 290, 4920, 2241, 287, 257, 4489, 64, 319, 262, 34686, 41976, 13, 357, 10915, 314, 2138, 1807, 340, 561, 423, 587, 10598, 393, 28537, 2014
        ],
        &device,
    );
    let expected_bx = expected.clone().slice(..20).reshape([5, 4]);
    let expected_by = expected.clone().slice(1..21).reshape([5, 4]);
    assert!(bx.equal(expected_bx).all().into_scalar());
    assert!(by.equal(expected_by).all().into_scalar());
}

#[test]
fn test_embedding() {
    let device = Cpu;
    let n_vocab = 5;
    let e_dim = 6;
    let e_config = EmbeddingConfig::new(n_vocab, e_dim);
    let e_layer = e_config.init::<NdArray>(&device);
    let x = Tensor::<NdArray, 2, Int>::from_ints([[1, 2, 3]], &device);
    let embeddings = e_layer.forward(x);
    println!("{}", embeddings);
}

#[test]
fn test_encoding_module() {
    let device = Cpu;
    let n_vocab = 50_000;
    let n_context = 4;
    let n_dim = 3;

    let text = "the quick brown fox jumped over the lazy dog";
    let tokenizer = Tiktokenizer::new();
    let stride = 1;

    let dataset = GPTDataset::<NdArray>::new(&text, tokenizer, n_context, stride, device.clone());
    let batcher = GPTBatcher::new();
    let dataloader = DataLoaderBuilder::new(batcher).batch_size(5).build(dataset);
    let (input, _) = dataloader.iter().next().unwrap();

    println!("{}", input);
    let embedding_layer = InputEmbedding::<NdArray>::new(n_vocab, n_context, n_dim, &device);
    let embeddings = embedding_layer.forward(input);
    println!("{}", embeddings);
}

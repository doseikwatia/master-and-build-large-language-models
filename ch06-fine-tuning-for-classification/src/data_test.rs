use burn::{
    backend::{Candle, candle::CandleDevice},
    data::{dataloader::{DataLoaderBuilder}, dataset::Dataset},
};

use crate::data::{SpamBatchItem, SpamBatcher, SpamDataset};
type BACKEND = Candle;

const DEVICE: CandleDevice = CandleDevice::Cpu;
const FILENAME: &str = "data/SMSSpamCollection";
const EOS: u32 = 50_256;

#[test]
fn test_spamdataset_init() {
    let max_content_length = Some(32);
    let dataset = SpamDataset::<BACKEND>::new(FILENAME, max_content_length, EOS, &DEVICE);
    //checking length of data
    let length = dataset.len();
    assert_eq!(length, 5574);
    //sampling data
    let (x, y) = dataset.get(0).unwrap();

    println!("{x}");
    println!("{y}");
}

#[test]
fn test_dataloader() {
    //setup
    let max_context_length = Some(4);
    let n_batch = 5;

    let dataset = SpamDataset::<BACKEND>::new(FILENAME, max_context_length, EOS, &DEVICE);
    let batcher = SpamBatcher::new();
    let dataloader = DataLoaderBuilder::new(batcher).batch_size(n_batch).build(dataset);
    let mut iter = dataloader.iter();
    let (bx, by):SpamBatchItem<BACKEND> = iter.next().unwrap();
    
    //tests
    let expected_bx_shape= [n_batch,max_context_length.unwrap()];
    let expected_by_shape = [n_batch,1];
    
    let bx_shape = bx.shape().dims();
    let by_shape = by.shape().dims();

    //assertion
    assert!(bx_shape == expected_bx_shape);
    assert!(by_shape == expected_by_shape);

    //displays
    println!("{bx}");
    println!("{by}");
}

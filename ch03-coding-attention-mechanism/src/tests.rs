use crate::attention::{CausalAttention, MultiHeadAttention, MultiHeadAttentionWrapper, SelfAttention};
use burn::{
    backend::{NdArray, ndarray::NdArrayDevice::Cpu},
    prelude::Backend,
    tensor::Tensor,
};
const INPUTS: [[f64; 3]; 6] = [
    [0.43, 0.15, 0.89], // Your     (x^1)
    [0.55, 0.87, 0.66], // journey  (x^2)
    [0.57, 0.85, 0.64], // starts   (x^3)
    [0.22, 0.58, 0.33], // with     (x^4)
    [0.77, 0.25, 0.10], // one      (x^5)
    [0.05, 0.80, 0.55], // step     (x^6)
];

#[test]
fn test_self_attention() {
    type B = NdArray<f32>;
    const D: usize = 2;
    let device = Cpu;
    B::seed(&device,123);
    let qkv_bias = false;
    let inputs = Tensor::<B, D>::from_floats(INPUTS, &device);
    let [_, d_in] = inputs.shape().dims();
    let d_out = 2;
    let self_attention = SelfAttention::<B>::new(d_in, d_out, qkv_bias, &device);
    let contexts = self_attention.forward(inputs);
    println!("{}", contexts);
}

#[test]
fn test_causal_attention() {
    type B = NdArray<f32>;
    const D: usize = 3;
    let device = Cpu;
    B::seed(&device,123);
    let qkv_bias = false;
    let inputs = Tensor::<B, D>::from_floats([INPUTS,INPUTS], &device);
    println!("{}",inputs);
    let input_dims: [usize; D] = inputs.shape().dims();
    let d_in = input_dims[D - 1];
    let d_out = 3;
    let context_length = input_dims[1];
    let dropout = 0.0;

    let causal_attention =
        CausalAttention::<B, D>::new(d_in, d_out, context_length, dropout, qkv_bias, &device);
    let contexts = causal_attention.forward(inputs);
    println!("{}", contexts);
}


#[test]
fn test_multi_attention_wrapper() {
    type B = NdArray<f32>;
    const D: usize = 3;
    let device = Cpu;
    B::seed(&device,123);
    let qkv_bias = false;
    let inputs = Tensor::<B, D>::from_floats([INPUTS,INPUTS], &device);
    println!("{}",inputs);
    let input_dims: [usize; D] = inputs.shape().dims();
    let d_in = input_dims[D - 1];
    let d_out = 2;
    let context_length = input_dims[1];
    let dropout = 0.0;
    let num_heads = 2;

    let multi_head_attention =
        MultiHeadAttentionWrapper::<B, D>::new(d_in, d_out, context_length, dropout, qkv_bias, num_heads,&device);
    let contexts = multi_head_attention.forward(inputs);
    println!("{}", contexts);
}


#[test]
fn test_multi_attention() {
    type B = NdArray<f32>;
    const D: usize = 3;
    let device = Cpu;
    B::seed(&device,123);
    let qkv_bias = false;
    let inputs = Tensor::<B, D>::from_floats([INPUTS,INPUTS], &device);
    println!("{}",inputs);
    let input_dims: [usize; D] = inputs.shape().dims();
    let d_in = input_dims[D - 1];
    let d_out = 2;
    let context_length = input_dims[1];
    let dropout = 0.0;
    let num_heads = 2;

    let multi_head_attention =
        MultiHeadAttention::<B>::new(d_in, d_out, context_length, dropout, qkv_bias, num_heads,&device);
    let contexts = multi_head_attention.forward(inputs);
    println!("{}", contexts);
}
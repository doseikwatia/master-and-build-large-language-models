use std::{fs, io::Write};
use thiserror::Error;

#[cfg(test)]
mod tests;
mod data;

pub use data::*;

#[derive(Debug, Error)]
pub enum LibError {
    #[error("network error: {0}")]
    Network(#[from] reqwest::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

pub async fn fetch_text_document(url: &str, filename: &str) -> Result<(),LibError> {
    let response = reqwest::get(url).await?;

    let content = response.bytes().await?;
    let mut file = fs::File::create(filename)?;
    file.write_all(&content)?;
    Ok(())
}


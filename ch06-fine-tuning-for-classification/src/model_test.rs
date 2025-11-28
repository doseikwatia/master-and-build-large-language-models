use burn::{
    module::Module,
    record::{FullPrecisionSettings, NamedMpkFileRecorder, Recorder},
};
use ch04::GPTConfig;

use crate::{
    Backend, DEVICE,
    data::{HAM, SPAM},
    model::{SpamClassifier, SpamClassifierRecord},
};

#[test]
fn test_spam_detection() {
    let cfg = GPTConfig::default();
    let model_path = "artifact/model.mpk";
    // Load model record on the backend's default device
    let record: SpamClassifierRecord<Backend> =
        NamedMpkFileRecorder::<FullPrecisionSettings>::new()
            .load(model_path.into(), &DEVICE)
            .expect("Should be able to load the model weights from the provided file");
    let mut model = SpamClassifier::<Backend>::new(cfg, &DEVICE);
    model = model.load_record(record);
    let data = vec![
        (
            "URGENT! You have won a 1 week FREE membership in our £100,000 Prize Jackpot! Txt the word: CLAIM to No: 81010 T&C www.dbuk.net LCCLTD POBOX 4403LDNW1A7RW18",
            SPAM,
        ),
        (
            "Great! I hope you like your man well endowed. I am  &lt;#&gt;  inches...",
            HAM,
        ),
    ];
    let messages = data.iter().map(|d| d.0.to_string()).collect();
    let preds = model.predict(messages, &DEVICE);
    assert!(
        data.iter()
            .zip(preds.iter())
            .all(|((_msg, expect), pred)| expect.eq(pred))
    );
}

import os
from dotenv import load_dotenv
from datasets import load_dataset

load_dotenv()

HF_TOKEN = os.getenv("HUGGING_FACE_TOKEN")


def load_dataset_data():
    dataset = load_dataset("opus_books", "en-fr", token=HF_TOKEN)
    dataset = dataset["train"].train_test_split(test_size=0.1)
    test_valid = dataset["test"].train_test_split(test_size=0.5)
    dataset = {
        "train": dataset["train"],
        "validation": test_valid["train"],
        "test": test_valid["test"]
    }
    return dataset

def extract_sentences(dataset, split="train"):
    en_sentences = []
    fr_sentences = []
    for item in dataset[split]:
        en = item["translation"]["en"].strip()
        fr = item["translation"]["fr"].strip()
        if en != "" and fr != "":
            en_sentences.append(en)
            fr_sentences.append(fr)
    return en_sentences, fr_sentences
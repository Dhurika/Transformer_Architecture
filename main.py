from data_loader import load_dataset_data,extract_sentences
import torch
from model.tokenizer import SimpleTokenizer
from model.embeddings import TokenEmbedding
from model.positional_encoding import PositionalEncoding
from model.multi_head_attention import MultiHeadAttention
from model.encoder_block import EncoderBlock


def main():
    dataset = load_dataset_data()
    # print(dataset)
    # # print(dataset["train"][0])
    # # for i in range(5):
    # #     print(dataset["train"][i])

    en_sentences, fr_sentences = extract_sentences(dataset)

    # print(len(en_sentences))
    # print(len(fr_sentences))

    #token id creation
    tokenizer = SimpleTokenizer()
    tokenizer.build_vocab(en_sentences)
    # print(tokenizer.encode("I love transformers"))

    #embedding
    vocab_size = len(tokenizer.word2id)
    print(vocab_size)
    d_model = 128
    #positional
    pos_encoder = PositionalEncoding(d_model)
    embedding_layer = TokenEmbedding(vocab_size, d_model)
    attention = MultiHeadAttention(d_model, num_heads=8)
    encoder = EncoderBlock(d_model=128, num_heads=8)

    
    #example
    sentence = "I love transformers"
    print("\nSentence:", sentence)
    # tokenizer
    tokens = tokenizer.encode(sentence)
    print("Token IDs:", tokens)
    tokens_tensor = torch.tensor(tokens)
    print("Token tensor shape:", tokens_tensor.shape)
    # embedding
    embedded = embedding_layer(tokens_tensor)
    print("\nEmbedding shape:", embedded.shape)
    # add batch dimension
    embedded = embedded.unsqueeze(0)
    print("After batch dimension:", embedded.shape)
    # positional encoding
    encoded = pos_encoder(embedded)
    print("\nAfter positional encoding:", encoded.shape)
    # multi-head attention
    encoder_output = encoder(encoded)
    print("\nEncoder output shape:", encoder_output.shape)
        

if __name__ == "__main__":
    main()
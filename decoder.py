import torch
import torch.nn as nn

from attention import MultiHeadAttention
from ffn import FeedForwardNetwork
from norm import LayerNorm


class DecoderBlock(nn.Module):
    def __init__(self, model_dim, num_heads, ff_dim):
        super().__init__()

        # Normalize the input before each sublayer.
        self.norm1 = LayerNorm(model_dim)
        self.norm2 = LayerNorm(model_dim)
        self.norm3 = LayerNorm(model_dim)

        # Sublayer 1: masked multi-head self-attention.
        self.self_attn = MultiHeadAttention(
            input_dim=model_dim, model_dim=model_dim, num_heads=num_heads
        )

        # Sublayer 2: encoder-decoder cross-attention
        self.cross_attn = MultiHeadAttention(
            input_dim=model_dim, model_dim=model_dim, num_heads=num_heads
        )

        # Sublayer 3: position-wise feed-forward network.
        self.ffn = FeedForwardNetwork(model_dim, ff_dim)

    def forward(self, x, encoder_output, self_mask=None, cross_mask=None):
        """
        x: [B, T_dec, D]
        encoder_output: [B, T_enc, D]

        self_mask: optional causal/padding mask for self-attention
        cross_mask: optional mask for cross-attention

        return [B, T_dec, D]
        """

        # Pre-LN masked self-attention + residual connection.
        x = x + self.self_attn(self.norm1(x), mask=self_mask)

        # Pre-LN cross-attention + residual connection.
        x = x + self.cross_attn(
            self.norm2(x),
            key_value=encoder_output,
            mask=cross_mask,
        )

        # Pre-LN feed-forward + residual connection.
        x = x + self.ffn(self.norm3(x))

        return x


class Decoder(nn.Module):
    def __init__(self, model_dim, num_heads, ff_dim, num_layers):
        super().__init__()

        # Create num_layers independent DecoderBlock instances.
        self.layers = nn.ModuleList(
            [
                DecoderBlock(
                    model_dim=model_dim,
                    num_heads=num_heads,
                    ff_dim=ff_dim,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, x, encoder_output, self_mask=None, cross_mask=None):
        """
        x: [B, T_dec, D]
        encoder_output: [B, T_enc, D]

        return [B, T_dec, D]
        """

        for layer in self.layers:
            x = layer(
                x, encoder_output, self_mask=self_mask, cross_mask=cross_mask
            )

        return x


def test_decoder_block():
    B = 2
    T_dec = 5
    T_enc = 10
    D = 64

    x = torch.randn(B, T_dec, D)
    encoder_output = torch.randn(B, T_enc, D)

    block = DecoderBlock(
        model_dim=D,
        num_heads=4,
        ff_dim=256,
    )

    y = block(x, encoder_output)

    assert y.shape == (B, T_dec, D)
    print("Decoder block test passed:", y.shape)


def test_decoder():
    B = 2
    T_dec = 5
    T_enc = 10
    D = 64

    x = torch.randn(B, T_dec, D)
    encoder_output = torch.randn(B, T_enc, D)

    decoder = Decoder(
        model_dim=D,
        num_heads=4,
        ff_dim=256,
        num_layers=3,
    )

    y = decoder(x, encoder_output)

    assert y.shape == (B, T_dec, D)
    print("Decoder test passed:", y.shape)


if __name__ == "__main__":
    test_decoder_block()
    test_decoder()

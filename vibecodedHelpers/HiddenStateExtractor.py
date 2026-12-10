
import ctypes
import numpy as np
from pathlib import Path
from llama_cpp import Llama
import llama_cpp

# Mostly vibe coded by ChatGPT. Minor adjustments were done manually.

class HiddenStateExtractor:

    def __init__(self, MODEL_PATH, N_CTX, OUTPUT_PATH, LAYERS_TO_CAPTURE = None):
        # ------------------------------------------------------------
        # Configuration
        # ------------------------------------------------------------

        self.MODEL_PATH = MODEL_PATH

        # None means capture every transformer layer.
        # Otherwise, specify the layer indices you want to inspect.
        self.LAYERS_TO_CAPTURE = LAYERS_TO_CAPTURE

        self.N_CTX = N_CTX

        self.OUTPUT_DIR = Path(OUTPUT_PATH)
        self.OUTPUT_DIR.mkdir(exist_ok=True)


        # ------------------------------------------------------------
        # Load the model
        # ------------------------------------------------------------

        self.llm = Llama(
            model_path=MODEL_PATH,
            n_ctx=N_CTX,
            n_batch=N_CTX,
            n_gpu_layers=0,  # Use CPU initially; change if desired.
            verbose=False,
        )

        # Underlying llama.cpp context
        self.ctx = self.llm._ctx.ctx

        self.n_layers = llama_cpp.llama_model_n_layer(self.llm.model)
        self.n_embd = llama_cpp.llama_model_n_embd(self.llm.model)

    def forwardPrompt(self, PROMPT):

        # Tokenize the prompt without adding any special tokens.
        tokens = self.llm.tokenize(
            PROMPT.encode("utf-8"),
            add_bos=True,
        )

        self.n_tokens = len(tokens)

        print(f"Layers:       {self.n_layers}")
        print(f"Hidden dim:   {self.n_embd}")
        print(f"Prompt tokens:{self.n_tokens}")


        # ------------------------------------------------------------
        # Select layers
        # ------------------------------------------------------------

        if self.LAYERS_TO_CAPTURE is None:
            layers = list(range(self.n_layers))
        else:
            layers = list(self.LAYERS_TO_CAPTURE)

        for layer in layers:
            if not 0 <= layer < self.n_layers:
                raise ValueError(f"Invalid layer index: {layer}")


        # ------------------------------------------------------------
        # Enable intermediate representation output
        # ------------------------------------------------------------

        for layer in layers:
            llama_cpp.llama_set_embeddings_layer_inp(
                self.ctx,
                layer,
                True,
            )

        # ------------------------------------------------------------
        # Run the prompt through the model
        # ------------------------------------------------------------

        # Evaluate the entire prompt in one batch.
        # This is a prefill pass, not autoregressive generation.
        self.llm.eval(tokens)

        # ------------------------------------------------------------
        # Extract hidden states
        # ------------------------------------------------------------

        hidden_states = {}

        for layer in layers:

            ptr = llama_cpp.llama_get_embeddings_layer_inp(
                self.ctx,
                layer,
            )

            if not ptr:
                raise RuntimeError(
                    f"No embeddings returned for layer {layer}. "
                    "Check your llama.cpp version and API."
                )

            # Copy the C memory into a NumPy array.
            # Do not keep a view of the C buffer, as it may be overwritten.
            array_type = ctypes.c_float * (self.n_tokens * self.n_embd)

            buffer = ctypes.cast(
                ptr,
                ctypes.POINTER(array_type),
            ).contents

            array = np.ctypeslib.as_array(buffer).copy()

            array = array.reshape(self.n_tokens, self.n_embd)

            hidden_states[layer] = array

            np.save(
                self.OUTPUT_DIR / f"layer_{layer:03d}.npy",
                array,
            )

            print(
                f"Layer {layer}: "
                f"shape={array.shape}, "
                f"dtype={array.dtype}"
            )


        # ------------------------------------------------------------
        # Example: inspect one token's representation
        # ------------------------------------------------------------

        token_index = -1  # Last prompt token

        for layer, array in hidden_states.items():

            vector = array[token_index]

            print(
                f"Layer {layer}: "
                f"norm={np.linalg.norm(vector):.6f}"
            )

        print("Done.")

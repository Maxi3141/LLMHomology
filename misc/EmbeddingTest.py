from vibecodedHelpers.HiddenStateExtractor import HiddenStateExtractor

MODEL_PATH  = "modelSaves/Qwen3.5-4B-Q8_0.gguf"
N_CONTEXT   = 2048
OUTPUT_PATH = "misc/storedHiddenEmbeddings/"
PROMPT      = "The Schrödinger equation describes the evolution of a quantum state."

embExtractor = HiddenStateExtractor(MODEL_PATH, N_CONTEXT, OUTPUT_PATH)
embExtractor.forwardPrompt(PROMPT)

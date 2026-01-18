
# Usage Guide

## 1. Train the Model
Run the training script. This will use the CPU or MPS (GPU) if available.
```bash
python src/train.py
```
This will take a few minutes on an M1 Pro. It will save the model to `data/ckpt.pt`.

## 2. Chat with the Model
After training, run the generation script to start a conversation.
```bash
python src/generate.py
```
Type your message when prompted with `You:`.
Type `quit` to exit.

## 3. Logs
Check the `logs/` directory for detailed execution logs of the training runs.

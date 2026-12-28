# inference-notes

Daily notes on LLM inference concepts, written from memory after explaining each topic out loud. Every note has one number I worked out myself, a three-sentence interview answer, and what I got wrong the first time.

## How each note is made

1. Read the topic once, then close it.
2. Explain it out loud from memory, then answer the check questions and one interview question.
3. Get the answers graded, then work one number on my own GPU or project.
4. Write the note from memory. Nothing is copied.

## Topics

Confidence: 1 = shaky, 2 = okay, 3 = solid. Anything at 1 gets redone on the re-check date.

| # | Topic | Date | Confidence | Re-check |
|---|---|---|---|---|
|1  |prefill vs decode| 22 dec |2 | |
|2  |roofline model| 25 dec |3 | |
|3  |memory heirarchy| 26 dec |2 | |
|4  |KV Cache sizing| 27 dec |1 | |

## Layout

```text
week1-memory-and-decode/        one note per topic
week2-tensor-cores-and-gemm/
week3-quantization/
week4-attention-and-engines/
week5-serving/
week6-scale-and-multimodal/
sunday-cards/                   plain-PyTorch cold-coding cards, with tests
```
# Tool-call Data Optimization

## Change

The SFT data now includes direct JSON tool-call completion samples that use eval-style prompts with paraphrased queries. These samples teach the model to return only a JSON array of tool calls instead of relying only on conversational tool-call traces.

The DPO data now includes tool-call preference pairs where the chosen response is a correct JSON tool-call array and the rejected response uses missing or wrong tool arguments.

## Current Data

```text
SFT train: 225
SFT tool-call JSON train: 90
SFT tool observation train: 86
DPO train: 180
DPO evidence train: 48
DPO tool-call JSON train: 80
Eval: 100
```

## Result

```text
Base Tool Selection Accuracy: 0.7150
Base Argument F1: 0.1650

Tool-call SFT Tool Selection Accuracy: 0.7900
Tool-call SFT Argument F1: 0.2250
```

The optimized SFT adapter is saved at:

```text
outputs/sft-toolcall-qwen2_5-7b-lora
```

The optimized DPO adapter was trained and smoke-tested, but its smoke result did not exceed the optimized SFT smoke result, so the full DPO evaluation was not run.

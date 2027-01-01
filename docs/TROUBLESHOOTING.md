# Troubleshooting / Разбор ошибок Windows

Historical experience on one RTX 3090; times and counts are observations, not promises.

| Failure | Meaning and response |
| --- | --- |
| Base-model check selected wrong checkpoint | Select the actual local HF directory, verify config and tokenizer; don't point verification at a checkpoint or an unrelated model. |
| Transformers `qwen3_5` KeyError | The installed architecture registry did not recognize the model. Match the reference Transformers build and architecture before training. Do not enable arbitrary remote model code. |
| Reference FLA fallback, interrupted at 5/50 (~1.63 h) | Missing or unsuitable accelerated kernels caused slow fallback. Verify native extensions and stop the trial if the fallback is unexpected. |
| UnicodeEncodeError | On Windows use UTF-8 output. Set `$env:PYTHONUTF8='1'` and `$env:PYTHONIOENCODING='utf-8'`; keep data/config as UTF-8. |
| causal_conv1d fallback, interrupted at 15/50 (~2.44 h) | Python fallback can be valid but impractically slow; the compiled extension must match Python, torch, CUDA and compiler. Check actual availability and runtime; do not claim installed package equals accelerated kernel. |

After corrections the historical 50-step smoke ran, then a 150-step run (42:54:32; 2048 sequence length, reported train loss 0.3774, eval loss 0.2615, token accuracy 0.9312). These measurements refer to that particular data/config/model, not a comparison proving improved quality. Five domain probes passed a narrow historical check; they do not establish generalized performance. In a separate historical content-fidelity audit, failures appeared in 11/200 and 14/200 reviewed items; the quality gate was not satisfied. No comparative quality gain is established. Model export historically produced BF16 merge (~51.78 GiB) and Q4_K_M (~15.66 GiB); no weights are distributed here.

Upstream references: [PyTorch](https://pytorch.org/), [FLA](https://github.com/fla-org/flash-linear-attention), [causal-conv1d](https://github.com/Dao-AILab/causal-conv1d), [Transformers](https://github.com/huggingface/transformers). Build only from verified source and license. The preview does not install native extensions automatically.

**Русский вывод:** пять первых попыток были прерваны по разным причинам. Проблема не решалась одной установкой CUDA: требовалось согласовать формат модели, версии Transformers, FLA, causal-conv1d и кодировку Windows. При неожиданном медленном fallback остановите короткий пробный прогон, проверьте реальное использование ядер, а не только наличие пакета. В открытом выпуске тяжёлая GPU-проверка не повторялась.
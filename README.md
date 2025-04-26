# ukrainian-llm-leadeboard
Comprehensive evaluation of LLM performance for Ukrainian language

inspired by spanish bench https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks/spanish_bench


lm_eval --model hf \
    --model_args pretrained=INSAIT-Institute/MamayLM-Gemma-2-9B-IT-v0.1,attn_implementation=flash_attention_2 \
    --tasks xlsum_uk \
    --batch_size auto \
    --apply_chat_template \
    --output_path ./eval-results \
    --log_samples \
    --include_path ./tasks \
    --limit 100 


VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm \
    --model_args pretrained=INSAIT-Institute/MamayLM-Gemma-2-9B-IT-v0.1,tensor_parallel_size=2,dtype=bfloat16,gpu_memory_utilization=0.8 \
    --tasks xlsum_uk \
    --batch_size auto \
    --output_path ./eval-results \
    --log_samples \
    --include_path ./tasks \
    --limit 100 


VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm     --model_args pretrained=google/gemma-3-12b-it,tensor_parallel_size=2,dtype=bfloat16,gpu_memory_utilization=0.8,max_model_len=6000     --tasks xlsum_uk     --batch_size auto     --output_path ./eval-results     --log_samples     --include_path ./tasks     --limit 100 --num_fewshot 5
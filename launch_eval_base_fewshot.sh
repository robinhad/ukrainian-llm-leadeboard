export HF_HUB_CACHE="/mnt/data/paniv/HF_HOME/hub"


VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=google/gemma-2-9b,tensor_parallel_size=2,gpu_memory_utilization=0.6,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3-base --log_samples --include_path ./tasks --num_fewshot 3 

VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=google/gemma-2-27b,tensor_parallel_size=2,gpu_memory_utilization=0.6,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3-base --log_samples --include_path ./tasks --num_fewshot 3 


VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=google/gemma-3-4b,tensor_parallel_size=2,gpu_memory_utilization=0.6,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3-base --log_samples --include_path ./tasks --num_fewshot 3 

VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=google/gemma-3-12b,tensor_parallel_size=2,gpu_memory_utilization=0.6,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3-base --log_samples --include_path ./tasks --num_fewshot 3 


VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=google/gemma-3-27b,tensor_parallel_size=2,gpu_memory_utilization=0.6,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3-base --log_samples --include_path ./tasks --num_fewshot 3 


VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=meta-llama/Llama-3.1-8B,tensor_parallel_size=2,gpu_memory_utilization=0.6,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3-base --log_samples --include_path ./tasks --num_fewshot 3 

VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=meta-llama/Llama-3.2-11B-Vision,tensor_parallel_size=2,gpu_memory_utilization=0.6,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3-base --log_samples --include_path ./tasks --num_fewshot 3 


VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=mistralai/Mistral-7B-v0.3,tensor_parallel_size=2,gpu_memory_utilization=0.6 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3-base --log_samples --include_path ./tasks --num_fewshot 3 

VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=mistralai/Mistral-Small-3.1-24B-Base-2503,tensor_parallel_size=2,gpu_memory_utilization=0.6,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3-base --log_samples --include_path ./tasks --num_fewshot 3 

VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=Qwen/Qwen3-8B-Base,tensor_parallel_size=2,gpu_memory_utilization=0.6,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3-base --log_samples --include_path ./tasks --num_fewshot 3 

VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=Qwen/Qwen3-14B-Base,tensor_parallel_size=2,gpu_memory_utilization=0.6,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3-base --log_samples --include_path ./tasks --num_fewshot 3 

VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=utter-project/EuroLLM-9B,tensor_parallel_size=2,gpu_memory_utilization=0.6 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3-base --log_samples --include_path ./tasks --num_fewshot 3 



#VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=robinhad/UAlpaca-2.0-Mistral-7B,tensor_parallel_size=2,gpu_memory_utilization=0.8,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-5 --log_samples --include_path ./tasks --num_fewshot 3 















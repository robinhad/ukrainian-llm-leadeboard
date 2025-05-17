export HF_HUB_CACHE="/mnt/data/paniv/HF_HOME/hub"
VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=CohereLabs/aya-expanse-8b,tensor_parallel_size=2,gpu_memory_utilization=0.6,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3 --log_samples --include_path ./tasks --num_fewshot 3

VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=CohereLabs/aya-vision-32b,tensor_parallel_size=2,gpu_memory_utilization=0.6,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3 --log_samples --include_path ./tasks --num_fewshot 3 

VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=CohereLabs/c4ai-command-a-03-2025,tensor_parallel_size=2,gpu_memory_utilization=0.6,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3 --log_samples --include_path ./tasks --num_fewshot 3 

VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=deepseek-ai/DeepSeek-R1-Distill-Llama-8B,tensor_parallel_size=2,gpu_memory_utilization=0.6,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3 --log_samples --include_path ./tasks --num_fewshot 3 

VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B,tensor_parallel_size=2,gpu_memory_utilization=0.6,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3 --log_samples --include_path ./tasks --num_fewshot 3 


VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=google/gemma-2-9b-it,tensor_parallel_size=2,gpu_memory_utilization=0.6,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3 --log_samples --include_path ./tasks --num_fewshot 3 

VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=google/gemma-2-27b-it,tensor_parallel_size=2,gpu_memory_utilization=0.6,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3 --log_samples --include_path ./tasks --num_fewshot 3 


VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=google/gemma-3-4b-it,tensor_parallel_size=2,gpu_memory_utilization=0.6,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3 --log_samples --include_path ./tasks --num_fewshot 3 

VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=google/gemma-3-12b-it,tensor_parallel_size=2,gpu_memory_utilization=0.6,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3 --log_samples --include_path ./tasks --num_fewshot 3 


VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=google/gemma-3-27b-it,tensor_parallel_size=2,gpu_memory_utilization=0.6,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3 --log_samples --include_path ./tasks --num_fewshot 3 


VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=INSAIT-Institute/MamayLM-Gemma-2-9B-IT-v0.1,tensor_parallel_size=2,gpu_memory_utilization=0.6,dtype=bfloat16,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3 --log_samples --include_path ./tasks --num_fewshot 3 

VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=meta-llama/Llama-3.1-8B-Instruct,tensor_parallel_size=2,gpu_memory_utilization=0.6,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3 --log_samples --include_path ./tasks --num_fewshot 3 

VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=meta-llama/Llama-3.2-11B-Vision-Instruct,tensor_parallel_size=2,gpu_memory_utilization=0.6,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3 --log_samples --include_path ./tasks --num_fewshot 3 

VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=microsoft/Phi-4-mini-instruct,tensor_parallel_size=2,gpu_memory_utilization=0.6,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3 --log_samples --include_path ./tasks --num_fewshot 3 

VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=microsoft/Phi-4-multimodal-instruct,tensor_parallel_size=2,gpu_memory_utilization=0.6,trust_remote_code=True,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3 --log_samples --include_path ./tasks --num_fewshot 3 

VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=mistralai/Mistral-7B-Instruct-v0.3,tensor_parallel_size=2,gpu_memory_utilization=0.6 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3 --log_samples --include_path ./tasks --num_fewshot 3 

VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=mistralai/Mistral-Small-3.1-24B-Instruct-2503,tensor_parallel_size=2,gpu_memory_utilization=0.6,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3 --log_samples --include_path ./tasks --num_fewshot 3 

VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=Qwen/Qwen2.5-VL-7B-Instruct,tensor_parallel_size=2,gpu_memory_utilization=0.6,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3 --log_samples --include_path ./tasks --num_fewshot 3 

VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=Qwen/Qwen2.5-VL-32B-Instruct,tensor_parallel_size=2,gpu_memory_utilization=0.6,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3 --log_samples --include_path ./tasks --num_fewshot 3 

VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=Qwen/Qwen3-8B,tensor_parallel_size=2,gpu_memory_utilization=0.6,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3 --log_samples --include_path ./tasks --num_fewshot 3 

VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=Qwen/Qwen3-14B,tensor_parallel_size=2,gpu_memory_utilization=0.6,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3 --log_samples --include_path ./tasks --num_fewshot 3 

VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=utter-project/EuroLLM-9B-Instruct,tensor_parallel_size=2,gpu_memory_utilization=0.6 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-3 --log_samples --include_path ./tasks --num_fewshot 3 



#VLLM_WORKER_MULTIPROC_METHOD=spawn lm_eval --model vllm --model_args pretrained=robinhad/UAlpaca-2.0-Mistral-7B,tensor_parallel_size=2,gpu_memory_utilization=0.8,max_model_len=8000 --tasks ukrainian_bench --batch_size auto --output_path ./eval-results-fewshot-5 --log_samples --include_path ./tasks --num_fewshot 3 















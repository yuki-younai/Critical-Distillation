
import sys
import os
import ctypes
import torch

print("=== GPU & vLLM Diagnostic Tool ===")
print(f"Python: {sys.version}")
print(f"PyTorch: {torch.__version__}")

print("\n--- 1. Ctypes libcuda check ---")
try:
    lib = ctypes.CDLL("libcuda.so.1")
    print("SUCCESS: Loaded libcuda.so.1")
except Exception as e:
    print(f"FAILURE: Could not load libcuda.so.1: {e}")

print("\n--- 2. PyTorch CUDA check ---")
try:
    is_available = torch.cuda.is_available()
    print(f"torch.cuda.is_available(): {is_available}")
    if is_available:
        try:
            device_count = torch.cuda.device_count()
            print(f"torch.cuda.device_count(): {device_count}")
            if device_count > 0:
                print(f"Current device: {torch.cuda.current_device()}")
                print(f"Device name: {torch.cuda.get_device_name(0)}")
        except Exception as e:
            print(f"ERROR calling torch.cuda functions: {e}")
    else:
        print("WARN: PyTorch thinks CUDA is not available.")
except Exception as e:
    print(f"CRITICAL: torch.cuda check crashed: {e}")

print("\n--- 3. vLLM Import check ---")
try:
    import vllm
    print(f"SUCCESS: Imported vllm version {vllm.__version__}")
    
    # Check for the wrapper that needs patching
    try:
        import vllm.distributed.device_communicators.cuda_wrapper as cuda_wrapper
        print("Found vllm.distributed.device_communicators.cuda_wrapper")
        if hasattr(cuda_wrapper, "find_loaded_library"):
            print(" - Has find_loaded_library (needs patching?)")
            
            # Test it
            try:
                path = cuda_wrapper.find_loaded_library("libcuda.so.1")
                print(f" - find_loaded_library('libcuda.so.1') returned: '{path}'")
                if path and " (deleted)" in path:
                    print("   -> DETECTED '(deleted)' suffix issue!")
            except Exception as e:
                print(f" - Error calling find_loaded_library: {e}")
        else:
            print(" - Does NOT have find_loaded_library")
            
    except ImportError:
        print("Could not import vllm.distributed.device_communicators.cuda_wrapper")
        
except ImportError as e:
    print(f"FAILURE: Could not import vllm: {e}")

print("\n--- 4. vLLM Simple Inference Test ---")
print("Attempting to initialize LLM (dry run)...")
try:
    # Use a small dummy model or just check if LLM class inits without GPU error
    # We won't actually load a model to save time/memory, just checking import and setup
    from vllm import LLM, SamplingParams
    print("vLLM classes imported successfully.")
    
    # We can try a minimal init if needed, but usually the import and basic checks are enough
    # to reveal the 'OS call failed' or libcuda issues.
    
except Exception as e:
    print(f"FAILURE during vLLM init attempt: {e}")

print("\n=== End of Diagnostics ===")

import subprocess
import time
import psutil
import sys
import os
from pathlib import Path  # Use pathlib for object-oriented path management
import argparse

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sincroniza o label studio com o diretório local que armazena os datasets."
    )

    parser.add_argument(
        "--image_dir",
        type=str,
        default="./original_images_resized/",
        help="Path to the directory containing .bmp image files. (default: ./data/)"
    )

    parser.add_argument(
        "--enc",
        action="store_true",
        help="Enable the --enc flag for the command to perform encoding."
    )

    parser.add_argument(
        "--dec",
        action="store_true",
        help="Enable the --dec flag for the command to perform decoding."
    )

    return parser.parse_args()

# Attempt to import the NVIDIA GPU monitoring library
try:
    from pynvml import *
    # Function to get VRAM usage
    def get_gpu_memory_usage():
        nvmlInit()
        handle = nvmlDeviceGetHandleByIndex(0)  # Assumes a single GPU at index 0
        info = nvmlDeviceGetMemoryInfo(handle)
        return info.used / (1024**2)  # Return VRAM in MB
    
    # Function to get total VRAM
    def get_gpu_total_memory():
        nvmlInit()
        handle = nvmlDeviceGetHandleByIndex(0)
        info = nvmlDeviceGetMemoryInfo(handle)
        return info.total / (1024**2) # Return total VRAM in MB

    def get_gpu_utilization():
        nvmlInit()
        handle = nvmlDeviceGetHandleByIndex(0)
        util = nvmlDeviceGetUtilizationRates(handle)
        return util.gpu
    
    VRAM_MONITORING_ENABLED = True
except ImportError:
    print("Warning: pynvml library not found. VRAM monitoring will be disabled. Install with 'pip install nvidia-ml-py'.")
    VRAM_MONITORING_ENABLED = False
except NVMLError as error:
    print(f"Warning: An NVIDIA Management Library error occurred: {error}. VRAM monitoring will be disabled.")
    VRAM_MONITORING_ENABLED = False

def run_command_with_monitoring(command):
    """
    Executes a single command and monitors its performance metrics.
    """
    print(f"--------------------------------------------------")
    print(f"Executing command: {' '.join(command)}")

    # Initialize a list to store memory usage samples
    ram_samples = []
    vram_samples = []
    
    # Get initial process information
    parent_process = psutil.Process(os.getpid())

    # Start the subprocess
    try:
        start_time = time.time()
        # Use Popen to allow for non-blocking monitoring
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
        
        # Monitor RAM and VRAM in real-time while the process is running
        while process.poll() is None:
            try:
                # RAM monitoring
                # Iterate through child processes to get total memory usage
                ram_usage_bytes = parent_process.memory_info().rss
                for child in parent_process.children(recursive=True):
                    ram_usage_bytes += child.memory_info().rss
                ram_samples.append(ram_usage_bytes)

                # VRAM monitoring
                if VRAM_MONITORING_ENABLED:
                    vram_samples.append(get_gpu_memory_usage())

            except (psutil.NoSuchProcess, psutil.AccessDenied):
                # Handle cases where a process terminates during monitoring
                pass
            
            # Sleep for a short interval to avoid high CPU usage by the monitor script
            time.sleep(0.1)

        # Process has finished, get final metrics
        end_time = time.time()
        
        # Wait for the process to complete and get output
        stdout, stderr = process.communicate()
        # Calculate max RAM and VRAM usage from samples
        max_ram_usage_bytes = max(ram_samples) if ram_samples else 0
        max_vram_usage_mb = max(vram_samples) if vram_samples else 0
        
        # Print results
        print(f"Command finished with return code: {process.returncode}")
        print(f"Execution time: {end_time - start_time:.4f} seconds")
        print(f"Max RAM usage: {max_ram_usage_bytes / (1024**2):.2f} MB")
        
        if VRAM_MONITORING_ENABLED:
            print(f"Max VRAM usage: {max_vram_usage_mb:.2f} MB")
            # Note: GPU utilization is a point-in-time snapshot, not an average.
            # You might want to sample this over time if a more granular view is needed.
            print(f"GPU Utilization: {get_gpu_utilization()}%")
        
        # Print stdout and stderr for debugging
        if stdout:
            print(f"\n--- STDOUT ---\n{stdout}")
        if stderr:
            print(f"\n--- STDERR ---\n{stderr}")
    
    except FileNotFoundError:
        print(f"Error: Command not found. Please check the command and its path.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        if 'process' in locals() and process.stderr:
            print(f"\n--- STDERR from subprocess ---\n{process.stderr.read()}")

# Main execution loop
if __name__ == "__main__":

    args = parse_args()

    commands = []
    image_directory = Path(args.image_dir)  # Define the directory as a Path object.
    # Ensure the directory exists using is_dir()
    if not image_directory.is_dir():
        print(f"Error: The directory '{image_directory}' does not exist.")
        # Exit the script with an error code if the directory is not found
        sys.exit(1)

    # Find all .bmp files using glob() on the Path object
    bmp_files = [f for f in image_directory.iterdir() if f.suffix == '.bmp' or f.suffix == '']

    if not bmp_files:
        print(f"No .bmp files found in '{image_directory}'. Please check the directory and file extension.")
    else:
        print(f"Found {len(bmp_files)} .bmp files. Generating commands...")
        for model in range(7):
            cmd = [
                    "python3", "content_weighed_360_compression/test/codec.py",
                    "--enc",
                    "--img-file", "/workspaces/E2E_inference/image_names.txt",
                    "--code-file", "/workspaces/E2E_inference/code_names.txt",
                    "--model-idx", str(model),
                    "--ssim",
                ]
            commands.append(cmd)
            cmd = [
                    "python3", "content_weighed_360_compression/test/codec.py",
                    "--test",
                    "--img-file", "/workspaces/E2E_inference/image_names.txt",
                    "--code-file", "/workspaces/E2E_inference/code_names.txt",
                    "--model-idx", str(model),
                    "--ssim",
                ]
            commands.append(cmd)
    if not commands:
        print("No commands to run. Exiting.")
    else:
        for cmd in commands:
            run_command_with_monitoring(cmd)

    print(f"--------------------------------------------------")
    print("All commands have been executed.")

import re
import os

def analyze_inference_log(log_content):
    """
    Parses a log file to extract performance metrics.

    Args:
        log_content (str): A string containing the entire log file content.

    Returns:
        A tuple containing:
        - Average encoding time (float)
        - Average decoding time (float)
        - Overall max VRAM usage (float)
        - A list of all bitrates found (list of floats)
    """
    encoding_times = []
    decoding_times = []
    bitrates = []
    max_vram_usage = 0.0

    # Regex patterns to find specific lines and extract floating point numbers
    enc_time_pattern = re.compile(r"Average coding time:([\d.]+)")
    dec_time_pattern = re.compile(r"Average decoding time:([\d.]+)")
    vram_pattern = re.compile(r"Max VRAM usage: ([\d.]+) MB")
    bitrate_pattern = re.compile(r"bitrate: ([\d.]+)bpp") # New pattern for bitrate

    # Iterate over each line in the log data
    for line in log_content.splitlines():
        # Search for encoding time
        enc_match = enc_time_pattern.search(line)
        if enc_match:
            encoding_times.append(float(enc_match.group(1)))
            continue

        # Search for decoding time
        dec_match = dec_time_pattern.search(line)
        if dec_match:
            decoding_times.append(float(dec_match.group(1)))
            continue

        # Search for VRAM usage
        vram_match = vram_pattern.search(line)
        if vram_match:
            current_vram = float(vram_match.group(1))
            if current_vram > max_vram_usage:
                max_vram_usage = current_vram
            continue
        
        # Search for bitrate
        bitrate_match = bitrate_pattern.search(line)
        if bitrate_match:
            bitrates.append(float(bitrate_match.group(1)))

    # Calculate averages
    avg_encoding_time = sum(encoding_times) / len(encoding_times) if encoding_times else 0
    avg_decoding_time = sum(decoding_times) / len(decoding_times) if decoding_times else 0

    return avg_encoding_time, avg_decoding_time, max_vram_usage, bitrates

def main():
    """
    Main function to execute the log analysis.
    """
    log_file_name = './logs_li.txt'
    avg_enc, avg_dec, vram, all_bitrates = 0, 0, 0, []

    if os.path.exists(log_file_name):
        print(f"Reading log file: '{log_file_name}'...")
        with open(log_file_name, 'r') as f:
            log_data_from_file = f.read()
        avg_enc, avg_dec, vram, all_bitrates = analyze_inference_log(log_data_from_file)
    else:
        print(f"Error: Log file '{log_file_name}' not found. Please place it in the same directory.")
        return

    # --- Print the main performance analysis ---
    print("\n📊" + "="*32)
    print("  Performance Analysis Summary")
    print("="*34)
    print(f"Average Encoding Time  : {avg_enc:.3f} seconds")
    print(f"Average Decoding Time  : {avg_dec:.3f} seconds")
    print(f"Overall VRAM Footprint : {vram:.2f} MB")
    print("="*34)

    # --- Print the bitrate analysis per model ---
    print("\n" + "📈" + "="*32)
    print("  Average Bitrate (BPP) per Model")
    print("="*34)

    chunk_size = 10
    if not all_bitrates:
        print("No bitrate information found in the log.")
    else:
        num_models = len(all_bitrates) // chunk_size
        for i in range(num_models):
            start_index = i * chunk_size
            end_index = start_index + chunk_size
            chunk = all_bitrates[start_index:end_index]
            avg_bitrate = sum(chunk) / len(chunk)
            print(f"Model {i+1:2d} (Images {start_index+1:3d}-{end_index:3d}) : {avg_bitrate:.4f} bpp")
        
        # Handle any leftover images if the total is not a multiple of 10
        if len(all_bitrates) % chunk_size != 0:
            start_index = num_models * chunk_size
            chunk = all_bitrates[start_index:]
            avg_bitrate = sum(chunk) / len(chunk)
            print(f"Model {num_models+1:2d} (Images {start_index+1:3d}-{len(all_bitrates):3d}) : {avg_bitrate:.4f} bpp (Partial)")

    print("="*34)


if __name__ == "__main__":
    main()
import re

def parse_bitrates(filename):
    bitrates = []

    # regex to find "bitrate: <number>bpp"
    pattern = re.compile(r"bitrate:\s*([\d.]+)bpp")

    with open(filename, "r") as f:
        for line in f:
            match = pattern.search(line)
            if match:
                bitrates.append(float(match.group(1)))
    # compute averages for each block of 10
    averages = [
        sum(bitrates[i:i+10]) / len(bitrates[i:i+10])
        for i in range(0, len(bitrates), 10)
        if len(bitrates[i:i+10]) == 10
    ]

    return averages

# Example usage
if __name__ == "__main__":
    averages = parse_bitrates("/workspaces/E2E_inference/logs_li2.txt")
    print(averages)

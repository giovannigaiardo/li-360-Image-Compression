apt-get install -y software-properties-common
add-apt-repository ppa:deadsnakes/ppa
apt-get update


# Install Python 3.10 and related packages
apt-get install -y python3.10 python3.10-venv python3.10-dev python3-pip

# Clean up
apt-get clean
rm -rf /var/lib/apt/lists/*

# Optionally, create a symlink for python3 pointing to python3.10
ln -s /usr/bin/python3.10 /usr/bin/python3

echo "alias python='/usr/bin/python3.10'" >> ~/.bashrc

source ~/.bashrc

pip install -r requirements.txt

apt-get update && apt-get install -y     python3-pil     python3-tk     python3-pil.imagetk

apt-get update && apt-get install ffmpeg libsm6 libxext6  -y 



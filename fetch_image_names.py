from pathlib import Path

# path to your folder
folder_path = Path("/workspaces/E2E_inference/ctc_dataset")

# output files
all_filenames_txt = Path("image_names.txt")
modified_filenames_txt = Path("code_names.txt")

with all_filenames_txt.open("w") as f_all, modified_filenames_txt.open("w") as f_mod:
    for file in folder_path.iterdir():
        if file.is_file() and "30fps" in file.name:
            # write original filename (with extension)
            f_all.write(folder_path.as_posix() + file.name + "\n")

            # create modified version (codes + filename without extension)
            modified = Path("codes") / file.stem
            f_mod.write(str(modified) + "\n")

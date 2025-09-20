# Execute the script under the dataset dir
import subprocess
from typing import List
import os

COOKIE_VALUE = "eyJ0eXAiOiJKV1QiLCJhbGciOiJIUzI1NiJ9.eyJhdWQiOiJkYXRhLnJ1Lm5sIiwic3ViIjoiMDAwOS0wMDAzLTk0ODctMTQ1NUBvcmNpZC5vcmciLCJpc3MiOiJkYXRhLnJ1Lm5sIiwiZXhwIjoxNzU2ODQ5OTI5LCJpYXQiOjE3NTY4NDYzMjl9.NLYVyaPZDtJAkGrxvnTbYaO81M-LfsCKPTtTAhhSguY"  # Replace with actual cookie value


DIR_SEP = "%2F"
BASE_URL = "https://data.ru.nl/api/collectionfiles/di/id/di_200540579/files/download/"
COOKIE = f"Cookie: prd_rdr_jwt={COOKIE_VALUE}"


"""
    sub-001 to sub-003
    each subject has  ses-001 to ses-010
    each ses has      eyelink, meg, and a scans.tsv file
    ses-001 also has  anat

    
    e.g., 


    'derivatives',
    'sourcedata',
    'stimuli',

    'sub-001/ses-001/anat',
    'sub-001/ses-001/eyelink',
    'sub-001/ses-001/meg',
    'sub-001/ses-001/sub-001_ses-001_scans.tsv'

    ...

    'sub-001/ses-010/eyelink',
    'sub-001/ses-010/meg',
    'sub-001/ses-010/sub-001_ses-010_scans.tsv',
    
    'LICENSE.txt',
    'MANIFEST.txt',
    'README.txt',
    'dataset_description.json',
    'participants.tsv',
"""


def wget_file(file_path: str) -> subprocess.Popen:
    url = BASE_URL + file_path.replace("/", DIR_SEP)
    dir = "/".join(file_path.split("/")[:-1])
    if dir:
        print(f"Creating directory {dir}")
        subprocess.run(["mkdir", "-p", dir], check=True)

    # subprocess.run(['wget', '-t', '1', f'--header={COOKIE}', url], check=True)
    proc = subprocess.Popen(["wget", "-t", "1", f"--header={COOKIE}", url])
    print(f"Downloading {url}")
    return proc


def generate_file_list() -> List:
    file_lists = [
        "derivatives",
        "sourcedata",
        "stimuli",
        "LICENSE.txt",
        "MANIFEST.txt",
        "README.txt",
        "dataset_description.json",
        "participants.tsv",
    ]
    for sub in range(1, 4):
        sub_id = f"sub-{sub:03d}"
        for ses in range(1, 11):
            ses_id = f"ses-{ses:03d}"
            if ses == 1:
                file_lists.append(f"{sub_id}/{ses_id}/anat")
            file_lists.append(f"{sub_id}/{ses_id}/eyelink")
            file_lists.append(f"{sub_id}/{ses_id}/meg")
            file_lists.append(f"{sub_id}/{ses_id}/{sub_id}_{ses_id}_scans.tsv")
    return file_lists


def download_files_in_batch(file_lists: List, batch_size: int, log_file: str) -> None:
    processes = []
    for i, file_path in enumerate(file_lists):
        # remove the already downloaded files
        if os.path.exists(file_path):
            os.remove(file_path)

        proc = wget_file(file_path)
        processes.append((file_path, proc))

        success_cnt = 0
        if (i + 1) % batch_size == 0 or (i + 1) == len(file_lists):
            for fp, proc in processes:
                exit_code = proc.wait()

                if exit_code == 0:
                    success_cnt += 1
                    print(f"Successfully downloaded {fp}")
                    with open(log_file, "a") as f:
                        f.write(fp + "\n")
                else:
                    print(f"Failed to download {fp}")

            if success_cnt == 0:
                raise RuntimeError("All downloads in the batch failed. Stopping.")
            processes = []


if __name__ == "__main__":

    log_file = "downloaded_file.log"
    batch_size = 5

    file_lists = generate_file_list()

    # touch the log file if not exists
    subprocess.run(["touch", log_file], check=True)

    # check if the file is already downloaded successfully
    with open(log_file, "r") as f:
        downloaded_files = set(line.strip() for line in f)

    # download it concurrently
    files_to_download = [file for file in file_lists if file not in downloaded_files]
    print(
        f"Skipping {len(file_lists) - len(files_to_download)} already downloaded files."
    )
    print(f"Total files to download: {len(files_to_download)}")
    download_files_in_batch(files_to_download, batch_size, log_file)

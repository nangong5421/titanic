import subprocess
import json
import os

def get_git_info():
    info = {
        "commit_hash": "unknown",
        "dirty": False
    }
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], stderr=subprocess.STDOUT).decode('utf-8').strip()
        info["commit_hash"] = commit
        
        status = subprocess.check_output(['git', 'status', '--porcelain'], stderr=subprocess.STDOUT).decode('utf-8').strip()
        info["dirty"] = len(status) > 0
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
    return info

def save_git_info(path: str):
    info = get_git_info()
    with open(path, 'w') as f:
        json.dump(info, f, indent=4)
